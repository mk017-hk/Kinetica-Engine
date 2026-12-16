#!/usr/bin/env python3
"""Convert GEM-X's two image backbones to ONNX, so they run on ONNX Runtime.

GEM-X spends nearly all its time in two DINOv3 ViT-H/16+ image backbones: the
native77 ViTPose keypoint detector's and the body network's. This exports
exactly those two networks (pictures in, feature maps out). GEM-X's own
cropping, its heads and everything after stay in PyTorch, so the ONNX
backbones can be checked number for number against the originals.

    python tools/export_gemx_onnx.py --models models/gemx

Writes models/gemx/onnx/{vitpose,body}_backbone.onnx (+ .data weights), an
8-bit copy of each (_int8: most weights in 8 bits, about 2x faster on CPUs
with 8-bit instructions, slightly less exact; check it on your footage), and
manifest.json (source checkpoint SHA-256, versions, largest difference from
PyTorch). The files are derived from the GEM-X weights: they stay out of Git
like the originals (models/ is gitignored), and MODELS.md's licence notes
for GEM-X apply to them unchanged.

Then: python tools/kinetica_gemx.py ... --backend onnx
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

NAMES = ("vitpose", "body")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models(models: Path):
    """The two GEM-X models exactly as kinetica_gemx.py loads them (CPU)."""
    from gem.common.pose2d import load_native77_detector
    from gem.inference.body_video import body_release, load_body_video_config
    from gem.pose.api import load_pose_checkpoint
    from kinetica_gemx import gemx_paths

    config_path, _ = gemx_paths(models)
    config = load_body_video_config(config_path)
    observations = config["observations"]
    detector = load_native77_detector(observations["checkpoint"], release_id=observations["release_id"],
                                      device="cpu", batch_size=2)
    pose = load_pose_checkpoint(config["pose"]["checkpoint"], body_release(config), device="cpu")
    return config, detector, pose


def capture_inputs(detector, pose):
    """Run each model once on a blank picture through GEM-X's own preparation
    and keep what reaches the backbone (its real input size)."""
    import torch
    from gem.inference.body_video import extract_body_features

    seen = {}

    def hook(name):
        def grab(module, args):
            seen.setdefault(name, args[0].detach().clone())
        return grab

    handles = [detector.model.backbone.register_forward_pre_hook(hook("vitpose")),
               pose.backbone.register_forward_pre_hook(hook("body"))]
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (1280, 720, 3), dtype=np.uint8) for _ in range(2)]
    boxes = np.array([[360, 640, 700], [360, 640, 700]], dtype=np.float32)
    K = torch.tensor([[1000.0, 0, 360], [0, 1000.0, 640], [0, 0, 1]], dtype=torch.float32)
    detector.predict(frames, torch.from_numpy(boxes))
    extract_body_features(frames, boxes, K, pose, batch_size=2, device="cpu")
    for h in handles:
        h.remove()
    return seen


def exportable(backbone, sample):
    """Make the ViTPose backbone's BF16 rotary steps exportable, unchanged.

    ONNX Runtime's CPU engine has no BF16 arithmetic. The detector computes
    its rotary tables in BF16 from the picture size alone, so they become
    constants for this network's fixed input size. Its Q/K rotation runs in
    BF16: PyTorch's CPU kernels compute each BF16 product or sum in FP32 and
    round it to BF16, so the same is written here as FP32 steps each rounded
    through BF16 (Cast there and back), giving the same numbers.
    """
    import types
    import torch
    from torch import nn
    from transformers.models.dinov3_vit.modeling_dinov3_vit import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    from gem.common.backbones.dinov3 import _BF16DetectorRope

    encoder = backbone.encoder
    if not isinstance(encoder.rope_embeddings, _BF16DetectorRope):
        return backbone
    cos, sin = encoder.rope_embeddings(sample)

    class FixedRope(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cos", cos.float())
            self.register_buffer("sin", sin.float())

        def forward(self, pixel_values):
            return self.cos, self.sin

    def bf16(t):
        return t.to(torch.bfloat16).to(torch.float32)

    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        batch, patches, _ = hidden_states.shape
        weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight))
        bias = torch.cat((self.q_proj.bias, torch.zeros_like(self.q_proj.bias), self.v_proj.bias))
        qkv = torch.nn.functional.linear(hidden_states, weight, bias)
        query, key, value = qkv.reshape(batch, patches, 3, self.num_heads, self.head_dim).unbind(2)
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
        c, s = position_embeddings
        n = s.shape[-2]

        def rotate(t):
            t = bf16(t)
            prefix, rest = t.split((t.shape[-2] - n, n), dim=-2)
            rest = bf16(bf16(rest * c) + bf16(rotate_half(rest) * s))
            return torch.cat((prefix, rest), dim=-2)

        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        output, weights = attention(self, rotate(query), rotate(key), value, attention_mask, dropout=0.0,
                                    scaling=self.scaling, **kwargs)
        return self.o_proj(output.reshape(batch, patches, -1).contiguous()), weights

    encoder.rope_embeddings = FixedRope()
    for layer in encoder.layer:
        layer.attention.forward = types.MethodType(forward, layer.attention)
    return backbone


def export(module, sample, path: Path, log):
    import tempfile
    import onnx
    import torch

    module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        raw = Path(scratch) / path.name
        with torch.inference_mode(False), torch.no_grad():
            torch.onnx.export(module, (sample,), str(raw), input_names=["images"], output_names=["features"],
                              dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}},
                              opset_version=18, dynamo=False, external_data=True)
        # One weights file beside the graph instead of one per tensor.
        model = onnx.load(str(raw))
        for old in (path, path.with_name(path.name + ".data")):
            old.unlink(missing_ok=True)
        onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=path.name + ".data")
    log(f"exported {path.name} in {time.time() - started:.0f} s")


def quantize(path: Path, log):
    """8-bit weights for the matrix products (ONNX Runtime dynamic
    quantization, per output channel). Each block's last MLP layer
    (down_proj) stays 32-bit: its inputs have a few very large values that
    8 bits cannot hold, and quantizing it moved the 3D pose by 2 cm typical
    and 36 cm worst on a real clip. Kept at 32 bits, that falls to 4 mm
    typical (see STATUS.md, "Faster GEM-X")."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    graph = onnx.load(str(path), load_external_data=False).graph
    keep = [n.name for n in graph.node if n.op_type == "MatMul" and "down_proj" in n.name]

    out = path.with_name(path.stem + "_int8.onnx")
    for old in (out, out.with_name(out.name + ".data")):
        old.unlink(missing_ok=True)
    started = time.time()
    quantize_dynamic(str(path), str(out), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=keep,
                     use_external_data_format=True)
    log(f"quantized {out.name} ({len(keep)} down_proj layers kept 32-bit) in {time.time() - started:.0f} s")
    return out


def compare(reference, sample, path: Path, threads: int):
    import onnxruntime as ort

    expected = reference.numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    got = session.run(None, {"images": sample.numpy()})[0]
    if got.shape != expected.shape:
        raise SystemExit(f"{path.name}: ONNX output {got.shape} != PyTorch {expected.shape}")
    diff = np.abs(got - expected)
    a = expected.reshape(expected.shape[0], expected.shape[1], -1)
    b = got.reshape(a.shape)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return {"shape": list(expected.shape), "max_abs_diff": float(diff.max()),
            "feature_cosine_min": float(cosine.min()), "feature_cosine_median": float(np.median(cosine)),
            "max_abs_value": float(np.abs(expected).max()),
            "relative_rms": float(np.sqrt((diff ** 2).mean() / (expected ** 2).mean()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=Path("models/gemx"))
    parser.add_argument("--out", type=Path, help="default: MODELS/onnx")
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads for the check (0: all)")
    parser.add_argument("--no-int8", action="store_true", help="skip the 8-bit copies")
    args = parser.parse_args()
    out = args.out or args.models / "onnx"
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    import torch
    import onnx
    import onnxruntime

    torch.set_grad_enabled(False)
    log("loading GEM-X")
    config, detector, pose = load_models(args.models)
    samples = capture_inputs(detector, pose)
    # What PyTorch gives, before anything is changed for export.
    with torch.no_grad():
        reference = {"vitpose": detector.model.backbone(samples["vitpose"]), "body": pose.backbone(samples["body"])}
    modules = {"vitpose": exportable(detector.model.backbone, samples["vitpose"]),
               "body": exportable(pose.backbone, samples["body"])}
    sources = {"vitpose": Path(config["observations"]["checkpoint"]), "body": Path(config["pose"]["checkpoint"])}
    manifest = {"format": "kinetica-gemx-onnx-v1", "torch": torch.__version__, "onnx": onnx.__version__,
                "onnxruntime": onnxruntime.__version__, "networks": {}}
    for name in NAMES:
        path = out / f"{name}_backbone.onnx"
        log(f"{name}: input {tuple(samples[name].shape)}")
        export(modules[name], samples[name], path, log)
        with torch.no_grad():
            rewritten = modules[name](samples[name])
        log(f"{name}: export form vs original PyTorch, largest difference "
            f"{(rewritten - reference[name]).abs().max().item():.2e}")
        check = compare(reference[name], samples[name], path, args.threads)
        log(f"{name}: largest difference from PyTorch {check['max_abs_diff']:.2e} "
            f"(values up to {check['max_abs_value']:.1f}; relative RMS {check['relative_rms']:.2e})")
        manifest["networks"][name] = {"file": path.name, "input": ["batch"] + list(samples[name].shape[1:]),
                                      "source_checkpoint": sources[name].name,
                                      "source_sha256": sha256(sources[name].resolve()), "check": check}
        if not args.no_int8:
            small = quantize(path, log)
            check8 = compare(reference[name], samples[name], small, args.threads)
            log(f"{name} int8: feature direction vs PyTorch, cosine min {check8['feature_cosine_min']:.4f} "
                f"median {check8['feature_cosine_median']:.4f}")
            manifest["networks"][name]["int8"] = {"file": small.name, "check": check8}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
