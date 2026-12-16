#!/usr/bin/env python3
"""Kinetica's 3D body stage: NVIDIA GEM-X on one followed player.

What this does, in plain terms
------------------------------
`kinetica_preview` has already found every person in every frame and, where
the pitch markings allow, measured the broadcast camera exactly. This stage
picks one player, follows their box from frame to frame, and asks GEM-X what
3D pose explains their pixels. GEM-X answers in the camera's own coordinates
(metres; x right, y down, z away from the lens). Kinetica's C++ side then puts
that body on the pitch using the calibrated camera (see BodyMotionLifter).

With --body-only the lens is assumed and the camera is static. The result
contains hip-relative movement and cannot provide pitch coordinates or speed.

In calibrated mode GEM-X is given Kinetica's own measurements instead of its built-in guesses:
  * the player's box, from Kinetica's detector (GEM-X's own detector was
    trained on Human-Art, which is licensed for non-commercial use only);
  * the real focal length, from calibration (GEM-X's guess assumes an ordinary
    lens, which is far too wide for a zoomed broadcast camera);
  * the camera's real rotation on every frame, from calibration (GEM-X's own
    estimate tracks background texture, and plain grass has too little);
  * the real 25 fps timing, instead of re-timing the clip to 30 fps by
    repeating frames.

Where calibration failed on a frame inside the range, the camera is
interpolated from its calibrated neighbours *only as input* to GEM-X, and the
frame is marked so that nothing downstream places it on the pitch.

It refuses, with a reason, rather than guess: a missing model, a player it
cannot follow, a frame that does not match what the preview saw, or a camera
gap longer than --max-camera-gap.

Usage
-----
  python tools/kinetica_gemx.py VIDEO FRAMES_JSONL OUTPUT_JSON
      (--seed FRAME:LOCAL_ID | --seed-px FRAME:X,Y)
      [--first FRAME] [--last FRAME] [--models models/gemx] [--device auto|cuda|mps|cpu]

FRAMES_JSONL is the frames.jsonl written by kinetica_preview for the same
video. LOCAL_ID is the P-number shown on the preview at that frame.
"""
from __future__ import annotations

import argparse
import hashlib
import tempfile
import time
import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rig import native

SCHEMA = "kinetica.body_motion/1"
CONTACT_NAMES = ["left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist"]
# Joints whose height above the sole matters when a foot is planted.
FOOT_JOINTS = ["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"]
PLANTED = 0.5   # a contact counts as planted at this probability (as BodyMotionLifter)


class Refusal(RuntimeError):
    """A clear reason not to produce a result."""


# ---------------------------------------------------------------------------
# Reading the preview's measurements
# ---------------------------------------------------------------------------

def load_frames(path: Path) -> dict[int, dict]:
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[int(row["frame"])] = row
    if not rows:
        raise Refusal(f"{path} has no frames")
    if "people_px" not in next(iter(rows.values())):
        raise Refusal(f"{path} has no person boxes; re-run it with the current kinetica_preview")
    frames = sorted(rows)
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise Refusal(f"{path} skips frames; it must be one continuous preview run")
    return rows


def centre(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def height(box) -> float:
    return float(box[3] - box[1])


def seed_box(rows: dict[int, dict], spec: str, pixel: bool) -> tuple[int, np.ndarray]:
    frame_text, _, value = spec.partition(":")
    frame = int(frame_text)
    if frame not in rows:
        raise Refusal(f"seed frame {frame} is not in the preview's frames")
    row = rows[frame]
    if pixel:
        x, y = (float(v) for v in value.split(","))
        boxes = [np.array(b[:4]) for b in row["people_px"]]
        if not boxes:
            raise Refusal(f"no person boxes at seed frame {frame}")
        distances = [np.hypot(*(centre(b) - (x, y))) for b in boxes]
        best = int(np.argmin(distances))
        if distances[best] > height(boxes[best]):
            raise Refusal(f"no person box near pixel ({x:.0f}, {y:.0f}) at frame {frame}")
        return frame, boxes[best]
    local_id = int(value)
    for player in row["players"]:
        if player["id"] == local_id:
            return frame, np.array(player["box_px"])
    raise Refusal(f"no lifted player P{local_id} at frame {frame}; check the preview video")


@dataclass
class Track:
    boxes: dict[int, np.ndarray]
    source: dict[int, str]   # "detected" or "interpolated"


def follow(rows: dict[int, dict], seed_frame: int, seed: np.ndarray, max_missing: int = 2) -> Track:
    """Follow one box forwards and backwards from the seed.

    Each step keeps the nearest box to the previous one. It stops at a shot cut,
    when the nearest box is too far or a different size, or when two boxes are
    close enough that it cannot tell which is the same person (stopping is
    better than silently swapping players). Up to `max_missing` frames without
    a detection are bridged by interpolating the box.
    """
    boxes = {seed_frame: seed}
    source = {seed_frame: "detected"}
    first, last = min(rows), max(rows)
    for step in (1, -1):
        previous, frame, missing = seed, seed_frame, []
        while True:
            # A cut separates this frame from the next one in the step direction.
            crossing = frame + step if step == 1 else frame
            nxt = frame + step
            if not first <= nxt <= last or rows[crossing]["cut"]:
                break
            gate = max(30.0, 0.5 * height(previous))
            options = []
            for b in rows[nxt]["people_px"]:
                b = np.array(b[:4])
                options.append((float(np.hypot(*(centre(b) - centre(previous)))), b))
            options.sort(key=lambda o: o[0])
            found = None
            if options and options[0][0] <= gate:
                d1, candidate = options[0]
                similar = abs(height(candidate) - height(previous)) <= 0.35 * height(previous)
                ambiguous = len(options) > 1 and options[1][0] <= gate and options[1][0] < 1.25 * d1 + 4
                if ambiguous:
                    break
                if similar:
                    found = candidate
            if found is None:
                missing.append(nxt)
                if len(missing) > max_missing:
                    break
                frame = nxt
                continue
            for k, gap in enumerate(missing, start=1):
                t = k / (len(missing) + 1)
                boxes[gap] = previous * (1 - t) + found * t
                source[gap] = "interpolated"
            missing = []
            boxes[nxt], source[nxt] = found, "detected"
            previous, frame = found, nxt
    return Track(boxes, source)


# ---------------------------------------------------------------------------
# The camera GEM-X is told about
# ---------------------------------------------------------------------------

def quaternion(R: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    if np.dot(a, b) < 0:
        b = -b
    d = min(1.0, float(np.dot(a, b)))
    angle = math.acos(d)
    if angle < 1e-9:
        return a
    return (math.sin((1 - t) * angle) * a + math.sin(t * angle) * b) / math.sin(angle)


def cameras(rows: dict[int, dict], frames: list[int], max_gap: int):
    """Per frame: K, world-to-camera R, centre C, and whether it was calibrated."""
    if any(rows[f].get("cut", False) for f in frames[1:]):
        raise Refusal("camera range crosses a shot cut")
    calibrated = [f for f in frames if rows[f]["calibrated"] and "world_to_camera" in rows[f]["camera"]]
    if not calibrated:
        raise Refusal("no frame in the followed range has a calibrated camera")
    K, R, C, known = [], [], [], []
    for f in frames:
        if f in calibrated:
            cam = rows[f]["camera"]
            focal, (cx, cy) = cam["focal_px"], cam["principal_px"]
            K.append([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
            R.append(np.array(cam["world_to_camera"], dtype=np.float64).reshape(3, 3))
            C.append(cam["xyz_m"])
            known.append(True)
            continue
        before = max((c for c in calibrated if c < f), default=None)
        after = min((c for c in calibrated if c > f), default=None)
        if before is None or after is None:
            raise Refusal(f"frame {f} lies outside the calibrated frames; trim the range")
        if after - before - 1 > max_gap:
            raise Refusal(
                f"the camera is unknown for {after - before - 1} frames ({before + 1}-{after - 1}); "
                f"choose a range without a gap longer than {max_gap}")
        t = (f - before) / (after - before)
        a, b = rows[before]["camera"], rows[after]["camera"]
        focal = (1 - t) * a["focal_px"] + t * b["focal_px"]
        cx = (1 - t) * a["principal_px"][0] + t * b["principal_px"][0]
        cy = (1 - t) * a["principal_px"][1] + t * b["principal_px"][1]
        K.append([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
        qa = quaternion(np.array(a["world_to_camera"]).reshape(3, 3))
        qb = quaternion(np.array(b["world_to_camera"]).reshape(3, 3))
        R.append(rotation(slerp(qa, qb, t)))
        C.append(list((1 - t) * np.array(a["xyz_m"]) + t * np.array(b["xyz_m"])))
        known.append(False)
    return np.array(K, dtype=np.float32), np.array(R, dtype=np.float32), np.array(C), known


# ---------------------------------------------------------------------------
# Decoding the same frames the preview saw
# ---------------------------------------------------------------------------

class ClipFrames(Sequence):
    """RGB frames [first, first+count) of a video, decoded on demand."""

    def __init__(self, path: Path, first: int, count: int, cache_mb: int = 0):
        import cv2
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise Refusal(f"cannot open {path}")
        self.first, self.count, self._next = first, count, None
        self.pts_ms = {}   # the decoder's timestamp for each frame it returned
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))

        # Alignment already visits every frame. Only retain RGB if the entire
        # interval fits so a streaming decode never thrashes a partial cache.
        required = self.width * self.height * 3 * count
        self.rgb = {} if 0 < required <= cache_mb * 1024**2 else None
        self.digest = hashlib.sha256()

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self.rgb is not None and index in self.rgb:
            return self.rgb[index]
        cv2 = self._cv2
        if self._next != index:
            # The same seek kinetica_preview uses, so both decode the same frame.
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, self.first + index)
            if abs(self._capture.get(cv2.CAP_PROP_POS_FRAMES) - (self.first + index)) > 0.5:
                raise Refusal(f"the decoder did not reach frame {self.first + index}")
        ok, bgr = self._capture.read()
        if not ok:
            raise Refusal(f"cannot decode frame {self.first + index}")
        self.pts_ms[index] = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        self._next = index + 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.rgb is not None:
            self.rgb[index] = rgb
        return rgb

    def thumbnail(self, index) -> np.ndarray:
        """The same 32x18 grey thumbnail kinetica_preview records as `fingerprint`."""
        cv2 = self._cv2
        rgb = self[index]
        self.digest.update(rgb)
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(grey, THUMBNAIL, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()


THUMBNAIL = (32, 18)


def normalised(thumbnail: np.ndarray) -> np.ndarray:
    """Remove brightness and contrast, which differ between video libraries."""
    centred = thumbnail - thumbnail.mean()
    return centred / max(float(centred.std()), 1e-6)


def check_frames(clip: ClipFrames, rows: dict[int, dict], frames: list[int]) -> dict:
    """Prove that frame i here is the preview's frame i, not a neighbour.

    Two video libraries can disagree about where a seek lands, and neighbouring
    frames look almost the same. So the proof is the decoder's own timestamp:
    every frame decoded here must carry exactly the timestamp the preview
    recorded for it. The pictures are compared as well, to catch a different
    video with the same timing: the run must look like the preview's run, and
    no shift of one or two frames may fit clearly better.
    """
    size = THUMBNAIL[0] * THUMBNAIL[1]
    expected = []
    for f in frames:
        text = rows[f].get("fingerprint", "")
        if len(text) != 2 * size or "pts_ms" not in rows[f]:
            raise Refusal(f"frame {f} has no timestamp or {THUMBNAIL[0]}x{THUMBNAIL[1]} fingerprint; "
                          "re-run kinetica_preview")
        expected.append(normalised(np.frombuffer(bytes.fromhex(text), dtype=np.uint8).astype(np.float64)))
    mine = []
    for i, f in enumerate(frames):
        mine.append(normalised(clip.thumbnail(i)))
        if abs(clip.pts_ms[i] - rows[f]["pts_ms"]) > 0.5:
            raise Refusal(f"frame {f} decodes with timestamp {clip.pts_ms[i]:.1f} ms here but "
                          f"{rows[f]['pts_ms']:.1f} ms in the preview; the seek landed on another frame")

    def difference(i, j):
        return float(np.sqrt(np.mean((mine[i] - expected[j]) ** 2)))

    shifts = {}
    for shift in (-2, -1, 0, 1, 2):
        pairs = [(i, i + shift) for i in range(len(frames)) if 0 <= i + shift < len(frames)]
        shifts[shift] = float(np.mean([difference(i, j) for i, j in pairs]))
    worst = max(difference(i, i) for i in range(len(frames)))
    nearest = min(shifts[s] for s in shifts if s != 0)
    # Unrelated pictures differ by about 1.4 on this scale; the same frame
    # decoded by two libraries by about 0.2.
    if worst > 0.5 or nearest < 0.9 * shifts[0]:
        raise Refusal("the decoded pictures do not match the preview's "
                      f"(mean difference by shift {shifts}, worst unshifted frame {worst:.3f}); "
                      "the video does not match frames.jsonl")
    return {"timestamps_match": True, "mean_difference_by_shift": shifts,
            "worst_frame_difference": worst}


# ---------------------------------------------------------------------------
# GEM-X
# ---------------------------------------------------------------------------

def gemx_paths(models: Path) -> tuple[Path, Path]:
    config = models / "body_video_native77.yaml"
    soma = models / "soma"
    needed = [config, models / "body_s240000.ckpt", models / "vitpose.pth",
              models / "motion_native77_e774_s292175.ckpt", models / "motion_stats_raw.npz",
              soma / "SOMA_neutral.npz", soma / "SOMA_template_rig.usda",
              soma / "SOMA_procedural_transforms.json", soma / "correctives_model.pt"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise Refusal("missing GEM-X files:\n  " + "\n  ".join(missing) +
                      "\nRun: python3 tools/download_models.py --profile gemx")
    return config, soma


def backend(request, cuda_available, vram, batch_size, mps_available=False):
    """Where the two image networks run: an NVIDIA card (cuda), an Apple
    Silicon GPU (mps) or the CPU. "auto" takes the first of those it finds."""
    if request == "cuda" and not cuda_available:
        raise Refusal("--device cuda requested but PyTorch cannot use CUDA")
    if request == "mps" and not mps_available:
        raise Refusal("--device mps requested but PyTorch cannot use an Apple GPU "
                      "(it needs an Apple Silicon Mac and macOS 12.3 or newer)")
    if request in ("cuda", "mps", "cpu"):
        device = request
    else:
        device = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    if batch_size is not None and batch_size < 1:
        raise Refusal("--batch-size must be positive")
    # Conservative starting points. ViTPose also runs flipped inputs.
    if device == "cuda":
        return device, batch_size or (32 if vram >= 64 * 1024**3 else 4)
    return device, batch_size or (8 if device == "mps" else 4)


def motion_device(device):
    """Where GEM-X's last stage (the short temporal network) runs. It takes
    frame times in float64, which Apple GPUs do not have, and it is under a
    second of the run, so on a Mac it stays on the CPU."""
    return "cpu" if device == "mps" else device


def use_mps_fallback():
    """Let PyTorch run any operation the Apple GPU lacks on the CPU instead of
    stopping. It must be set before torch is imported."""
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def mps_ready():
    import torch
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def feature_key(clip, xys, intrinsics, settings, checkpoint):
    # Include the full decoded RGB content, not a path, mtime or thumbnail.
    h = clip.digest.copy()
    h.update(str((clip.height, clip.width, len(clip))).encode())
    h.update(np.ascontiguousarray(xys))
    if intrinsics is not None:
        h.update(np.ascontiguousarray(intrinsics))
    h.update(json.dumps(settings, sort_keys=True).encode())
    with Path(checkpoint).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_features(folder, name, key, shape, compute, log):
    """Cache detector/encoder outputs only. Always rerun motion and alignment."""
    path = folder / f"{name}-{key}.npz" if folder else None
    if path and path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            values = archive["data"]
            if (values.shape != shape or values.dtype != np.float32 or
                    not np.isfinite(values).all() or archive["key"].item() != key):
                raise Refusal(f"invalid {name} cache: {path}")
        log(f"Reusing verified inputs for {name}")
        return values
    values = compute()
    if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
        raise Refusal(f"unexpected {name} output")
    if path:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with pending.open("wb") as file:
                np.savez(file, key=key, data=values)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return values


ONNX_FORMAT = "kinetica-gemx-onnx-v1"


def onnx_providers(device: str):
    """The fastest ONNX Runtime engine this machine has, CPU last."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    wanted = (["CUDAExecutionProvider"] if device == "cuda" else []) + [
        "CoreMLExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    if intel_mac() and os.environ.get("KINETICA_ORT_COREML") != "1":
        # CoreML on an Intel Mac has no Neural Engine to use, and GEM-X's 8-bit
        # layers are not CoreML operations, so the CPU engine is used there.
        # KINETICA_ORT_COREML=1 tries CoreML anyway.
        wanted.remove("CoreMLExecutionProvider")
    return [p for p in wanted if p in available]


def intel_mac() -> bool:
    import platform
    return sys.platform == "darwin" and platform.machine() == "x86_64"


def onnx_backbone_files(folder: Path, sources: dict, precision="fp32"):
    """The ONNX files to use for each backbone, after checking the manifest
    written by tools/export_gemx_onnx.py: refuses a missing or foreign
    manifest, a missing network or precision, and files made from other
    GEM-X weights than the ones loaded now."""
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise Refusal(f"No ONNX backbones in {folder}. Run tools/export_gemx_onnx.py first")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != ONNX_FORMAT:
        raise Refusal(f"{manifest_path} is not a Kinetica GEM-X ONNX manifest")
    files = {}
    for name, source in sources.items():
        entry = manifest.get("networks", {}).get(name)
        if entry is None:
            raise Refusal(f"{manifest_path} has no {name} backbone")
        if entry["source_sha256"] != file_sha256(Path(source).resolve()):
            raise Refusal(f"{name} ONNX backbone was made from different GEM-X weights; export it again")
        if precision == "int8":
            if "int8" not in entry:
                raise Refusal(f"{manifest_path} has no 8-bit {name} backbone; export without --no-int8")
            entry = entry["int8"]
        path = folder / entry["file"]
        if not path.exists():
            raise Refusal(f"{path} is missing; export the ONNX backbones again")
        files[name] = path
    return files


def onnx_backbones(folder: Path, sources: dict, device: str, log, precision="fp32"):
    """ONNX Runtime sessions for the two GEM-X backbones, as drop-in
    replacements for the PyTorch ones."""
    files = onnx_backbone_files(folder, sources, precision)
    import torch
    import onnxruntime as ort

    providers = onnx_providers(device)

    class OnnxBackbone(torch.nn.Module):
        def __init__(self, path):
            super().__init__()
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(path), options, providers=providers)

        def forward(self, images):
            out = self.session.run(None, {"images": images.detach().cpu().numpy().astype(np.float32, copy=False)})[0]
            # Back to where the rest of the network runs (GPU or CPU).
            return torch.from_numpy(out).to(images.device)

    backbones = {name: OnnxBackbone(path) for name, path in files.items()}
    log(f"ONNX Runtime {ort.__version__} backbones ({precision}) on {providers[0]}")
    return backbones


_SHA_CACHE = {}


def file_sha256(path: Path) -> str:
    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def run_gemx(clip, boxes_xyxy, K, R, fps, models: Path, device: str, log,
             batch_size=4, feature_cache=None, static_camera=False, onnx_dir=None, onnx_precision="fp32"):
    import torch
    from dataclasses import asdict
    from gem.common.detectors.tracks import smooth_boxes, square_crops
    from gem.common.pose2d import load_native77_detector
    from gem.inference.body_video import body_release, extract_body_features, load_body_video_config
    from gem.inference.camera_motion import camera_motion
    from gem.inference.motion import load_predictor, run_motion
    from gem.motion.api import MotionConditionSpec
    from gem.motion.frontend.joint_sets import get_observation_schema
    from gem.pose.api import load_pose_checkpoint

    config_path, _ = gemx_paths(models)
    config = load_body_video_config(config_path)
    expected = MotionConditionSpec(**config["motion"]["condition_spec"])
    schema = get_observation_schema(expected.observation_joint_set)
    release = body_release(config)
    planned = MotionConditionSpec(f"{release.pose_release_id}:pose_tokens",
                                  config["observations"]["release_id"], schema.name)
    if planned != expected:
        raise Refusal(f"GEM-X model files do not belong together: {planned} != {expected}")
    # GEM-X's own crop rule, applied to Kinetica's boxes.
    xys = square_crops(smooth_boxes(boxes_xyxy.astype(np.float32)), 1.2).astype(np.float32)
    intrinsics = torch.from_numpy(K)
    onnx = None
    if onnx_dir is not None:
        onnx = onnx_backbones(onnx_dir, {"vitpose": config["observations"]["checkpoint"],
                                         "body": config["pose"]["checkpoint"]}, device, log, onnx_precision)

    log("GEM-X 1/4: 2D keypoints (ViTPose, 77 joints)")
    observations = config["observations"]
    def key(stage, matrix):
        if not feature_cache:
            return None
        settings = ["kinetica-features-v1", config[stage], torch.__version__, device,
                    batch_size, asdict(expected)] + (["onnx", onnx_precision] if onnx else [])
        return feature_key(clip, xys, matrix, settings, config[stage]["checkpoint"])

    def detect():
        detector = load_native77_detector(observations["checkpoint"],
                                          release_id=observations["release_id"],
                                          device=device, batch_size=batch_size)
        if detector.release_id != expected.observation_source:
            raise Refusal("GEM-X detector release mismatch")
        if onnx:
            detector.model.backbone = onnx["vitpose"]
        return detector.predict(clip, xys).cpu().numpy()

    keypoints = torch.from_numpy(cached_features(
        feature_cache, "vitpose", key("observations", None), (len(clip),77,3), detect, log))

    if static_camera:
        log("GEM-X 2/4: static camera assumption for body-only reconstruction")
        camera = camera_motion(clip, K, boxes_xyxy, mode="static")
    else:
        log("GEM-X 2/4: calibrated camera")
        camera = camera_motion(clip, K, boxes_xyxy, mode="provided", rotations=R)

    log("GEM-X 3/4: body features")
    def encode():
        pose = load_pose_checkpoint(config["pose"]["checkpoint"], release, device=device)
        if onnx:
            pose.backbone = onnx["body"]
        tokens, version = extract_body_features(
            clip, xys, intrinsics, pose, batch_size=batch_size, device=device)
        if version != expected.pose_release_id:
            raise Refusal("GEM-X body feature release mismatch")
        return tokens.cpu().numpy()

    features = torch.from_numpy(cached_features(
        feature_cache, "body", key("pose", K), (len(clip),1024), encode, log))
    actual = planned
    count = len(clip)
    sequence = {
        "condition_spec": asdict(actual),
        "length": torch.tensor([count]),
        "f_imgseq": features.unsqueeze(0),
        "kp2d_native77": keypoints.unsqueeze(0),
        "bbx_xys": torch.from_numpy(xys).unsqueeze(0),
        "K_fullimg": intrinsics.unsqueeze(0).clone(),
        "cam_angvel": camera["cam_angvel"].unsqueeze(0),
        # Real timing: GEM-X converts seconds to its own 30 Hz units.
        "frame_times": (torch.arange(count, dtype=torch.float64) / fps).unsqueeze(0),
        "sampling_fps": float(fps),
    }
    final = motion_device(device)
    log("GEM-X 4/4: temporal body motion" + (f" (on {final})" if final != device else ""))
    predictor = load_predictor(config["motion"]["checkpoint"], config["motion"],
                               stats_path=config["motion"].get("stats"), device=final)
    result = run_motion(predictor, sequence, device=final)
    return result, keypoints.numpy(), xys


def body_geometry(result, soma: Path, device="cpu"):
    """Camera-space joints per frame, and the body's own rest measurements."""
    import torch
    from gem.motion.geometry import MotionGeometry

    geometry = MotionGeometry(str(soma), device=device)
    params = result["pred_soma_params_incam"]
    with torch.no_grad():
        # Preserve the reference per-frame shape convention. Avoid building,
        # copying and concatenating a full vertex mesh for every moving pose.
        parts = []
        count = params["body_pose"].shape[1]
        for start in range(0, count, geometry.chunk_size):
            stop = min(start + geometry.chunk_size, count)
            values = {}
            for name in ("global_orient","body_pose","identity_coeffs","scale_params","transl"):
                a = params[name]
                if name in ("identity_coeffs","scale_params") and a.ndim == 2:
                    a = a[:,None].expand(-1,count,-1)
                values[name] = a[0,start:stop].to(device=device, dtype=torch.float32)
            chunk = geometry.body_model(**values, pose2rot=True, return_joints_only=True,
                                        repose_to_bind_pose=True)
            parts.append(chunk["joints"].cpu())
        joints = torch.cat(parts).numpy().astype(np.float64)
        rest = {
            "body_pose": torch.zeros_like(params["body_pose"][:, :1]),
            "global_orient": torch.zeros_like(params["global_orient"][:, :1]),
            "transl": torch.zeros_like(params["transl"][:, :1]),
            # The body's shape is the same on every frame; average out rounding.
            "identity_coeffs": params["identity_coeffs"].mean(1, keepdim=True),
            "scale_params": params["scale_params"].mean(1, keepdim=True),
        }
        out = geometry(rest)
        # The skeleton native rotations are played on: SOMA's T-pose joint
        # orientations and this body's rest offsets (see tools/rig/native.py).
        skeleton = geometry.body_model(**{k: v[0] for k, v in rest.items()}, pose2rot=True,
                                       return_joints_only=True, repose_to_bind_pose=True)
        runtime = geometry.body_model.runtime
        orient = runtime.procedural_transforms.source_joint_orient.double().cpu().numpy()
        offsets = native.rest_offsets(skeleton["transforms"].double().cpu().numpy())[0]
    rest_joints = out["joints"][0, 0].numpy().astype(np.float64)
    vertices = out["vertices"][0, 0].numpy().astype(np.float64)
    if (list(runtime.public_joint_names) != ["Root"] + native.NAMES
            or runtime.batched_skinning.source_global_translation_joint_idx != 1):
        raise Refusal("SOMA's public skeleton differs from the one native playback expects")
    return joints, rest_joints, vertices, {"joint_orient": orient, "rest_offsets_m": offsets}


def assumed_camera(count, width, height, focal=None):
    focal = float(np.hypot(width, height)) if focal is None else focal
    if not np.isfinite(focal) or not 0 < focal <= np.finfo(np.float32).max:
        raise Refusal("--focal-px must be positive and finite")
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
    return (np.tile(k, (count, 1, 1)), np.tile(np.eye(3, dtype=np.float32), (count, 1, 1)),
            np.zeros((count, 3)), [False] * count)


def floor_heights(lowest, planted_soles):
    """The floor under each frame, from the soles GEM-X says are planted.

    `lowest` is each frame's lowest sole height; `planted_soles` each frame's
    planted sole heights (possibly empty). A planted sole is on the floor, so
    a frame with one takes the lowest of them as its floor. Frames between
    take their floor by straight-line interpolation from the nearest planted
    frames either side (held before the first and after the last), so a jump
    keeps its height, but never above the frame's lowest sole: no foot goes
    through the grass. With no planted frame at all the clip shares one
    floor, the 10th percentile of the lowest sole. Returns (floor per frame,
    how many frames had a planted foot)."""
    lowest = np.asarray(lowest, dtype=float)
    known = np.array([len(p) > 0 for p in planted_soles])
    if not known.any():
        return np.full(len(lowest), float(np.percentile(lowest, 10))), 0
    at = np.flatnonzero(known)
    value = np.array([min(planted_soles[t]) for t in at])
    return np.minimum(np.interp(np.arange(len(lowest)), at, value), lowest), int(known.sum())


def upright_joints(joints_cam, world, names, above_sole, return_transforms=False, planted=None, report=None):
    """Align to estimated gravity. Floor spread is P90 minus P10 of the lowest sole.

    With return_transforms, also return each frame's levelling rotation and
    offset: upright = rotation @ camera + offset (rows of rotation are the
    upright x, y, z axes in camera coordinates).

    `planted` maps foot joint names to per-frame booleans (GEM-X's contacts).
    With it, each frame's floor comes from its planted soles (floor_heights):
    on an uncalibrated shot GEM-X's distance error turns into height error,
    so one floor for the whole clip leaves planted feet floating or sunk.
    A `report` dict receives how the floor was set."""
    if (joints_cam.shape != world.shape or joints_cam.shape[1:] != (len(names), 3)
            or not np.isfinite(world).all() or not np.isfinite(joints_cam).all()):
        raise Refusal("Invalid body-only geometry")
    index = {n: i for i, n in enumerate(names)}
    out = np.zeros_like(joints_cam)
    rotations = np.zeros((len(joints_cam), 3, 3))
    lowest, planted_soles = [], []
    if planted is not None:
        if not planted or any(n not in FOOT_JOINTS or len(on) != len(joints_cam) for n, on in planted.items()):
            raise Refusal("Planted feet must be foot joints with one flag per frame")
    for t in range(len(joints_cam)):
        # The rotation taking this frame's camera-space body onto the world body.
        a = joints_cam[t] - joints_cam[t].mean(0)
        b = world[t] - world[t].mean(0)
        u, singular, vt = np.linalg.svd(a.T @ b)
        if singular[1] < 1e-9:
            raise Refusal("Cannot align a collapsed skeleton")
        d = np.sign(np.linalg.det(u @ vt))
        to_world = (u @ np.diag([1, 1, d]) @ vt).T
        up = to_world.T @ np.array([0.0, 1.0, 0.0])          # world up, in camera axes
        ahead = np.array([0.0, 0.0, 1.0]) - up * up[2]         # line of sight, levelled
        if np.linalg.norm(ahead) < 1e-6:
            raise Refusal("No horizontal viewing direction")
        ahead /= np.linalg.norm(ahead)
        left = np.cross(up, ahead)
        frame = np.stack([ahead, left, up])                    # rows: new x, y, z
        rotations[t] = frame
        out[t] = joints_cam[t] @ frame.T
        soles = [out[t, index[n], 2] - above_sole[n] for n in FOOT_JOINTS]
        lowest.append(min(soles))
        if planted is not None:
            planted_soles.append([out[t, index[n], 2] - above_sole[n] for n, on in planted.items() if on[t]])
    lowest = np.array(lowest)
    spread = float(np.percentile(lowest, 90) - np.percentile(lowest, 10)) * 100.0
    if planted is None:
        floor, from_contact = np.full(len(out), float(np.percentile(lowest, 10))), 0
    else:
        floor, from_contact = floor_heights(lowest, planted_soles)
    if report is not None:
        heights = [min(p) for p in planted_soles if p] if planted is not None else []
        report.update(floor="planted feet, interpolated between" if from_contact else "lowest sole, one for the clip",
                      floor_frames_from_contact=from_contact,
                      planted_sole_spread_cm=float(np.percentile(heights, 90) - np.percentile(heights, 10)) * 100.0
                      if heights else None)
    out[..., 2] -= floor[:, None]
    hips = out[:, index["Hips"], :2].copy()
    out[..., :2] -= hips[:, None, :]
    if not return_transforms:
        return out, spread
    offsets = np.concatenate([-hips, -floor[:, None]], axis=1)
    return out, spread, rotations, offsets


def rest_measurements(rest_joints, vertices, names):
    index = {n: i for i, n in enumerate(names)}
    up = rest_joints[index["Head"]] - rest_joints[index["Hips"]]
    up /= np.linalg.norm(up)
    heights = vertices @ up
    sole, top = heights.min(), heights.max()
    above = {n: float(rest_joints[index[n]] @ up - sole) for n in FOOT_JOINTS}
    return float(top - sole), above


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("frames_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--seed", help="FRAME:LOCAL_ID, the P-number on the preview at that frame")
    who.add_argument("--seed-px", help="FRAME:X,Y, a pixel on the player at that frame")
    parser.add_argument("--first", type=int, help="first frame to keep (default: as far as followed)")
    parser.add_argument("--last", type=int, help="last frame to keep")
    parser.add_argument("--models", type=Path, default=Path("models/gemx"))
    parser.add_argument("--device", choices=["auto","cpu","cuda","mps"], default="auto",
                        help="auto: NVIDIA GPU, then Apple GPU (mps), then CPU")
    parser.add_argument("--batch-size", type=int, help="frames per neural network call")
    parser.add_argument("--backend", choices=["torch", "onnx"], default="torch",
                        help="run GEM-X's two image backbones in PyTorch or ONNX Runtime "
                             "(tools/export_gemx_onnx.py makes the ONNX files)")
    parser.add_argument("--onnx-dir", type=Path, help="default: MODELS/onnx")
    parser.add_argument("--onnx-precision", choices=["fp32", "int8"], default="fp32",
                        help="int8: 8-bit backbones, about 4x faster on a CPU, slightly less exact")
    parser.add_argument("--frame-cache-mb", type=int, default=1024, help="RGB budget in MiB, 0 streams")
    parser.add_argument("--feature-cache", type=Path, help="private folder for reusable image features")
    parser.add_argument("--body-only", action="store_true",
                        help="for shots with no calibrated camera: measure the body's pose only. No position "
                             "on the pitch, no speed. The lens is assumed (see --focal-px) and 'up' is GEM-X's estimate")
    parser.add_argument("--focal-px", type=float,
                        help="with --body-only: focal length in pixels (default: the picture's diagonal, GEM-X's own guess)")
    parser.add_argument("--max-camera-gap", type=int, default=25,
                        help="longest run of uncalibrated frames bridged as GEM-X input (default 25)")
    args = parser.parse_args(argv)

    started = time.monotonic()
    def log(message):
        print(f"[{time.monotonic()-started:.2f}s] {message}", flush=True)

    if args.output.exists():
        raise Refusal(f"{args.output} exists; choose a new file")
    gemx_paths(args.models)
    rows = load_frames(args.frames_jsonl)
    seed_frame, seed = seed_box(rows, args.seed or args.seed_px, pixel=args.seed is None)
    track = follow(rows, seed_frame, seed)
    followed = sorted(track.boxes)
    log(f"followed frames {followed[0]}-{followed[-1]} ({len(followed)} frames, "
        f"{sum(s == 'interpolated' for s in track.source.values())} bridged)")

    # Keep the followed span inside the requested range and between the first
    # and last calibrated frames, so no camera is invented at either end.
    keep = [f for f in followed if (args.first is None or f >= args.first) and
            (args.last is None or f <= args.last)]
    calibrated = [f for f in keep if rows[f]["calibrated"]]
    if not args.body_only and args.focal_px is not None:
        raise Refusal("--focal-px requires --body-only")
    span = keep if args.body_only else calibrated
    if not span:
        raise Refusal("no followed frames in range" if args.body_only else
                      "no calibrated frame in range. Use --body-only to omit pitch placement")
    frames = list(range(span[0], span[-1] + 1))
    if len(frames) < 8:
        raise Refusal(f"only {len(frames)} usable frames. GEM-X needs a longer clip")
    if not args.body_only:
        K, R, C, known = cameras(rows, frames, args.max_camera_gap)

    use_mps_fallback()
    import torch
    cuda = args.device in ("auto", "cuda") and torch.cuda.is_available()
    free = torch.cuda.mem_get_info()[0] if cuda else 0
    mps = args.device in ("auto", "mps") and mps_ready()
    device, batch = backend(args.device, cuda, free, args.batch_size, mps)
    if args.frame_cache_mb < 0:
        raise Refusal("--frame-cache-mb cannot be negative")
    clip = ClipFrames(args.video, frames[0], len(frames), args.frame_cache_mb)
    log(f"Device {device}, batch {batch}, decoded frame cache {clip.rgb is not None}")
    alignment = check_frames(clip, rows, frames)
    shifts = alignment["mean_difference_by_shift"]
    log("decoded frames line up with the preview: mean difference "
        + ", ".join(f"{s:+d}: {v:.3f}" for s, v in shifts.items()))
    if args.body_only:
        K, R, C, known = assumed_camera(len(frames), clip.width, clip.height, args.focal_px)
        log(f"Assumed lens {K[0, 0, 0]:.1f} px. No pitch position or speed.")
    log(f"GEM-X range {frames[0]}-{frames[-1]}: {len(frames)} frames, {sum(known)} calibrated")
    boxes = np.array([track.boxes[f] for f in frames], dtype=np.float32)
    result, keypoints, xys = run_gemx(clip, boxes, K, R, clip.fps, args.models, device, log, batch, args.feature_cache,
                                     static_camera=args.body_only,
                                     onnx_dir=(args.onnx_dir or args.models / "onnx") if args.backend == "onnx" else None,
                                     onnx_precision=args.onnx_precision)

    log("Reconstructing joints (SOMA body model)")
    from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES
    from gem.motion.postprocess.contact import SOMA_CONTACT_JOINT_IDS
    names = list(SOMA77_JOINT_NAMES)
    if names != native.NAMES:
        raise Refusal("GEM-X joint order differs from the SOMA-77 rig")
    # The joint each contact output describes: "planted" means that joint is
    # still, as GEM-X was trained to predict.
    contact_joints = [names[i] for i in SOMA_CONTACT_JOINT_IDS]
    if len(contact_joints) != len(CONTACT_NAMES):
        raise Refusal("this GEM-X version reports a different set of contacts")
    _, soma = gemx_paths(args.models)
    joints, rest_joints, vertices, soma_rest = body_geometry(result, soma, motion_device(device))
    standing, above_sole = rest_measurements(rest_joints, vertices, names)
    contacts = torch.sigmoid(result["static_conf_logits"][0]).numpy()

    if args.body_only:
        world = body_geometry({"pred_soma_params_incam": result["pred_soma_params_global"]}, soma,
                              motion_device(device))[0]
        planted = {n: contacts[:, contact_joints.index(n)] >= PLANTED for n in contact_joints if n in FOOT_JOINTS}
        floor_report = {}
        upright, spread, level, level_offset = upright_joints(joints, world, names, above_sole,
                                                              return_transforms=True, planted=planted,
                                                              report=floor_report)

    # How well GEM-X's 3D joints land on its own 2D observations.
    projected = joints[..., :2] / joints[..., 2:3] * K[:, None, [0, 1], [0, 1]] + K[:, None, [0, 1], [2, 2]]
    # Fingers ("LeftHandThumb1", ...) are too small to judge at broadcast range.
    body = [i for i, n in enumerate(names)
            if not (n.startswith(("LeftHand", "RightHand")) and n not in ("LeftHand", "RightHand"))]
    error = np.linalg.norm(projected[:, body] - keypoints[:, body, :2], axis=-1)
    confident = keypoints[:, body, 2] > 0.5

    if not confident.any():
        raise Refusal("No confident joint observations for checking the fit")
    try:
        repo = Path(__import__("gem").__file__).resolve().parents[1]
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except Exception:  # an installed wheel has no git history
        commit = None

    out = {
        "schema": SCHEMA,
        "body_only": args.body_only,
        "video": {"file": args.video.name, "fps": clip.fps, "width": clip.width, "height": clip.height},
        "seed": {"frame": seed_frame, "spec": args.seed or args.seed_px},
        "model": {
            "name": "NVIDIA GEM-X Body Motion (native77, final775)",
            "code_commit": commit,
            "observations": "vitpose77-dinov3-huge-metrosim-256x192-v1",
            "body_model": "SOMA 0.3.3",
            "boxes": "Kinetica YOLOX-s COCO, followed by tools/kinetica_gemx.py",
            "camera": ("static assumption with estimated gravity" if args.body_only else
                       "Kinetica calibration (provided rotations and focal length)"),
            "backbones": (f"ONNX Runtime {args.onnx_precision} (tools/export_gemx_onnx.py)"
                          if args.backend == "onnx" else "PyTorch"),
        },
        "joint_names": names,
        "joint_parents": native.PARENTS,
        "rotation_format": "SOMA axis-angle radians, global_orient in camera, body_pose in joint order after Hips",
        "contact_names": CONTACT_NAMES,
        "contact_joints": contact_joints,
        "rest_standing_height_m": standing,
        "rest_height_above_sole_m": above_sole,
        "diagnostics": {
            "followed_frames": [followed[0], followed[-1]],
            "frames_with_calibrated_camera": int(sum(known)),
            "frames_bridged_camera": 0 if args.body_only else int(len(known) - sum(known)),
            "frames_assumed_camera": len(known) if args.body_only else 0,
            "frames_bridged_box": int(sum(track.source[f] == "interpolated" for f in frames)),
            "reprojection_px_median": float(np.median(error[confident])),
            "reprojection_px_p95": float(np.percentile(error[confident], 95)),
            "frame_alignment": alignment,
        },
        "frames": [],
    }
    params = {k: v.detach().cpu().numpy() for k, v in result["pred_soma_params_incam"].items()
              if k in ("global_orient", "body_pose", "transl", "scale_params", "identity_coeffs")}
    decoded = native.forward_kinematics(
        native.native_local_rotations(params["global_orient"][0], params["body_pose"][0], soma_rest["joint_orient"]),
        soma_rest["rest_offsets_m"], params["transl"][0])[:, 1:, :3, 3]
    native_mm = native.worst_joint_mm(decoded, joints) if decoded.shape == joints.shape else np.inf
    if not native_mm <= native.PLAYBACK_LIMIT_MM:
        raise Refusal(f"Native rotations do not reproduce SOMA's joints (worst {native_mm:.3f} mm)")
    log(f"native rotations reproduce SOMA's joints to {native_mm:.4f} mm")
    out["soma_rest"] = {
        "space": "SOMA public skeleton with virtual Root first; metres; column vectors",
        "convention": "L[j] = O[parent]^T exp(aa[j]) O[j]; world[j] = world[parent] [L[j] | t[j]]; "
                      "t[Hips] = transl; Root identity",
        "public_joint_names": ["Root"] + native.NAMES,
        "public_parents": native.PUBLIC_PARENTS,
        "joint_orient": soma_rest["joint_orient"].reshape(-1, 9).tolist(),
        "rest_offsets_m": soma_rest["rest_offsets_m"].tolist(),
    }
    out["diagnostics"]["native_vs_soma_mm_max"] = native_mm
    channels = native.prediction_channels(params, keypoints, [clip.pts_ms[i] for i in range(len(frames))])
    for i, f in enumerate(frames):
        out["frames"].append({
            **next(channels),
            "frame": f,
            "box_px": [round(float(v), 2) for v in boxes[i]],
            "box_source": track.source[f],
            "camera": {
                "calibrated": bool(known[i]),
                "method": rows[f].get("camera_source", "calibrated") if known[i] else (
                    "assumed_static" if args.body_only else "interpolated"),
                "grass_flow": rows[f].get("grass_flow") if known[i] else None,
                "focal_px": float(K[i, 0, 0]),
                "principal_px": [float(K[i, 0, 2]), float(K[i, 1, 2])],
                "xyz_m": [float(v) for v in C[i]],
                "world_to_camera": [float(v) for v in R[i].ravel()],
            },
            "contact_prob": contacts[i].tolist(),
            "joints_cam_m": joints[i].tolist(),
        })
        if args.body_only:
            out["frames"][-1].update(joints_upright_m=upright[i].tolist(), fingerprint=rows[f]["fingerprint"],
                                     upright_from_camera={"rotation": level[i].ravel().tolist(),
                                                          "offset_m": level_offset[i].tolist()})
    if args.body_only:
        out["diagnostics"]["floor_disagreement_cm"] = spread
        out["diagnostics"].update(floor_report)
    native.validate_layout(out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
    d = out["diagnostics"]
    log(f"wrote {args.output}: {len(frames)} frames, rest height {standing:.2f} m, "
        f"2D fit median {d['reprojection_px_median']:.1f} px (p95 {d['reprojection_px_p95']:.1f})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Refusal, ValueError) as why:
        print(f"kinetica_gemx refused: {why}", file=sys.stderr)
        sys.exit(1)
