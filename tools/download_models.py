#!/usr/bin/env python3
"""Download the models Kinetica needs, into ./models (which is gitignored).

Only commercially usable weights are listed here. Every entry records its
source, licence and training data; the same details are mirrored in
MODELS.md. Nothing is bundled with the repository.

Usage:
    python3 tools/download_models.py                 # fetch the default set
    python3 tools/download_models.py --profile fast  # smallest/fastest models
    python3 tools/download_models.py --profile all   # every ONNX variant
    python3 tools/download_models.py --profile gemx  # the 3D body model (7.3 GB)
    python3 tools/download_models.py --list          # show what is available
    python3 tools/download_models.py --verify        # verify the selected profile

No account, API key or payment is required for any of these.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
USER_AGENT = "KineticaModelFetcher/1.0"


@dataclass
class Model:
    """One downloadable model, with the provenance we are obliged to record."""

    key: str
    filename: str
    url: str
    licence: str
    training_data: str
    source: str
    role: str
    sha256: str
    notes: str = ""
    profiles: tuple[str, ...] = field(default_factory=lambda: ("default",))


# --------------------------------------------------------------------------
# Detection: Megvii YOLOX, Apache-2.0, trained on COCO.
# COCO annotations are CC-BY-4.0; the images carry their own Flickr terms.
# This is the standard arrangement for detection weights.
# --------------------------------------------------------------------------
YOLOX_BASE = "https://huggingface.co/hr16/yolox-onnx/resolve/main"

# --------------------------------------------------------------------------
# 3D body: NVIDIA GEM-X Body Motion and the SOMA body model it outputs, pinned
# to exact Hugging Face revisions. Used by tools/kinetica_gemx.py. Its own
# person detector (YOLOX trained on Human-Art, non-commercial) is not fetched:
# Kinetica supplies the boxes from yolox_s_coco.onnx instead.
# --------------------------------------------------------------------------
GEMX_BASE = "https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c"
SOMA_BASE = "https://huggingface.co/nvidia/SOMA-X/resolve/d281db2d01553f7230c56e764cec00fe27ef23f7"
GEMX_LICENCE = ("NVIDIA Open Model License (model card; the repository's LICENSE file "
                "is Apache-2.0). See the open question in MODELS.md")
GEMX_DATA = ("NVIDIA in-house motion capture rendered as synthetic video, plus real "
             "images under commercial-compatible licences, labelled automatically")
SOMA_DATA = "SizeUSA, TripleGangers and Bones RigPlay body scans, bought by NVIDIA"


def gemx(key: str, path: str, sha256: str, role: str, notes: str = "") -> Model:
    return Model(key=key, filename=f"gemx/{path}", url=f"{GEMX_BASE}/{path}", sha256=sha256,
                 licence=GEMX_LICENCE, training_data=GEMX_DATA,
                 source="NVIDIA GEM-X (nvidia/GEM-X on Hugging Face)", role=role,
                 notes=notes, profiles=("gemx",))


def soma(key: str, path: str, sha256: str, role: str) -> Model:
    return Model(key=key, filename=f"gemx/soma/{path}", url=f"{SOMA_BASE}/{path}",
                 sha256=sha256, licence="Apache-2.0", training_data=SOMA_DATA,
                 source="NVIDIA SOMA 0.3.3 (nvidia/SOMA-X on Hugging Face)", role=role,
                 profiles=("gemx",))


# --------------------------------------------------------------------------
MODELS: list[Model] = [
    Model(
        key="yolox-tiny",
        sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
        filename="yolox_tiny_coco.onnx",
        url=f"{YOLOX_BASE}/yolox_tiny.onnx",
        licence="Apache-2.0",
        training_data="COCO 2017 (person class used)",
        source="Megvii YOLOX, re-uploaded at hr16/yolox-onnx",
        role="player detection",
        notes="416x416 input. Fastest; misses small/distant players.",
        profiles=("fast", "all"),
    ),
    Model(
        key="yolox-s",
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        filename="yolox_s_coco.onnx",
        url=f"{YOLOX_BASE}/yolox_s.onnx",
        licence="Apache-2.0",
        training_data="COCO 2017 (person class used)",
        source="Megvii YOLOX, re-uploaded at hr16/yolox-onnx",
        role="player detection",
        notes="640x640 input. Good speed/accuracy balance.",
        profiles=("default", "all"),
    ),
    Model(
        key="yolox-m",
        sha256="21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
        filename="yolox_m_coco.onnx",
        url=f"{YOLOX_BASE}/yolox_m.onnx",
        licence="Apache-2.0",
        training_data="COCO 2017 (person class used)",
        source="Megvii YOLOX, re-uploaded at hr16/yolox-onnx",
        role="player detection",
        notes="640x640 input. Most accurate of the three, ~2x slower than -s.",
        profiles=("accurate", "all"),
    ),
    Model(
        key="movenet-thunder",
        filename="movenet_thunder.onnx",
        url=("https://huggingface.co/Xenova/movenet-singlepose-thunder/resolve/"
             "38296077a99667cdad67af5096ce7eeb9b327453/onnx/model.onnx"),
        sha256="3dca9f6e5f8a64dc9935a5be06fd8bf81bf01e696c9c05c6f2a650e0a401b763",
        licence="Apache-2.0",
        training_data="COCO and Google Active",
        source="Google MoveNet SinglePose Thunder, ONNX conversion by Xenova",
        role="2D pose (COCO-17, coordinates and scores)",
        profiles=("fast", "default", "accurate", "all"),
    ),
    gemx("gemx-body", "body_s240000.ckpt",
         "e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959",
         "3D body features per frame (DINOv3 ViT-H backbone)", "3.5 GB"),
    gemx("gemx-keypoints", "vitpose.pth",
         "8e3eec71dbd6bb745eba8c6debe3e4b97bcfd1d01f300099f2eedf50b9a80c8e",
         "77-joint 2D keypoints (ViTPose with a DINOv3-H backbone)", "3.4 GB"),
    gemx("gemx-motion", "motion_native77_e774_s292175.ckpt",
         "c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa",
         "3D body motion over time, with foot contacts"),
    gemx("gemx-stats", "motion_stats_raw.npz",
         "b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6",
         "normalisation statistics for gemx-motion"),
    gemx("gemx-config", "body_video_native77.yaml",
         "796a306aca61e0c928888a23d74996740795bfa7cd1735bdc184d1e5274a02d7",
         "release settings tying the GEM-X files together"),
    gemx("gemx-licence", "LICENSE",
         "d1a7d615ab8eff4de143b1456f46dabf232f54daf0fcf9a70442bb6f637a9e95",
         "licence file shipped with the weights"),
    soma("soma-body", "SOMA_neutral.npz",
         "5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63",
         "SOMA body shape model"),
    soma("soma-rig", "SOMA_template_rig.usda",
         "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856",
         "SOMA skeleton rig"),
    soma("soma-procedural", "SOMA_procedural_transforms.json",
         "9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509",
         "SOMA procedural joint transforms"),
    soma("soma-correctives", "correctives_model.pt",
         "411d061a651051a7a4ec941543495d35eac21e5a7a69c8ce042b89cd12772a43",
         "SOMA pose-corrective shapes"),
    soma("soma-licence", "LICENSE",
         "d1a7d615ab8eff4de143b1456f46dabf232f54daf0fcf9a70442bb6f637a9e95",
         "licence file shipped with SOMA"),
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"


def download(model: Model, dest_dir: Path, force: bool, timeout: int = 900) -> bool:
    dest = dest_dir / model.filename
    if dest.exists() and not force:
        if sha256_of(dest) != model.sha256:
            print(f"Checksum mismatch for {dest}. Use --force to replace it.", file=sys.stderr)
            return False
        print(f"  = {model.key:<16} already present ({human(dest.stat().st_size)})")
        return True

    print(f"  ↓ {model.key:<16} {model.url.rsplit('/', 1)[-1]}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    # Stream to disk while hashing: some files are several gigabytes.
    digest, size = hashlib.sha256(), 0
    try:
        req = urllib.request.Request(model.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                digest.update(chunk)
                out.write(chunk)
                size += len(chunk)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"    FAILED: {exc}", file=sys.stderr)
        return False

    if digest.hexdigest() != model.sha256:
        tmp.unlink(missing_ok=True)
        print(f"Checksum mismatch for {model.key}", file=sys.stderr)
        return False

    tmp.replace(dest)
    print(f"    saved {model.filename} ({human(size)})")
    print(f"    sha256 {model.sha256}")
    return True


def list_models() -> None:
    print("\nAvailable models\n" + "=" * 78)
    for m in MODELS:
        print(f"\n  {m.key}  ({m.role})")
        print(f"    file     : {m.filename}")
        print(f"    licence  : {m.licence}")
        print(f"    trained  : {m.training_data}")
        print(f"    source   : {m.source}")
        if m.notes:
            print(f"    notes    : {m.notes}")
        print(f"    profiles : {', '.join(m.profiles)}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="default",
                    choices=["default", "fast", "accurate", "all", "gemx"],
                    help="which set of models to fetch (default: default)")
    ap.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    ap.add_argument("--list", action="store_true", help="list models and exit")
    ap.add_argument("--verify", action="store_true",
                    help="check all selected files and fail on missing or mismatched SHA-256")
    args = ap.parse_args()

    if args.list:
        list_models()
        return 0

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.verify:
        print(f"\nModels in {out}:")
        ok = True
        for m in MODELS:
            if args.profile not in m.profiles:
                continue
            p = out / m.filename
            digest = sha256_of(p) if p.is_file() else "missing"
            print(f"  {m.filename}  {digest}")
            ok &= digest == m.sha256
        return 0 if ok else 1

    wanted = [m for m in MODELS if args.profile in m.profiles]
    if not wanted:
        print(f"No models in profile '{args.profile}'", file=sys.stderr)
        return 1

    print(f"\nFetching profile '{args.profile}' into {out}\n")
    free = shutil.disk_usage(out).free
    print(f"  disk free: {human(free)}\n")

    ok = 0
    for m in wanted:
        if download(m, out, args.force):
            ok += 1

    print(f"\n{ok}/{len(wanted)} models ready in {out}")

    if ok != len(wanted):
        return 1

    print("\nNext:")
    if args.profile == "gemx":
        print("  Install the GEM-X Python package (see MODELS.md), then run")
        print("  tools/kinetica_gemx.py on a kinetica_preview frames.jsonl.")
        return 0
    print("  ./build/bin/kinetica_overlay <video.mp4> out.mp4 \\")
    print(f"      --detector {out}/{wanted[0].filename} \\")
    print(f"      --pose {out}/movenet_thunder.onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
