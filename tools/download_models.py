#!/usr/bin/env python3
"""Download the ONNX models Kinetica needs, into ./models (which is gitignored).

Only permissively licensed, commercially usable weights are listed here.
Every entry records its source, licence and training data; the same details
are mirrored in MODELS.md. Nothing is bundled with the repository.

Usage:
    python3 tools/download_models.py                 # fetch the default set
    python3 tools/download_models.py --profile fast  # smallest/fastest models
    python3 tools/download_models.py --profile all   # every variant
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


def fetch(url: str, timeout: int = 900) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download(model: Model, dest_dir: Path, force: bool) -> bool:
    dest = dest_dir / model.filename
    if dest.exists() and not force:
        if sha256_of(dest) != model.sha256:
            print(f"Checksum mismatch for {dest}. Use --force to replace it.", file=sys.stderr)
            return False
        print(f"  = {model.key:<12} already present ({human(dest.stat().st_size)})")
        return True

    print(f"  ↓ {model.key:<12} {model.url.rsplit('/', 1)[-1]}")
    try:
        blob = fetch(model.url)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"    FAILED: {exc}", file=sys.stderr)
        return False

    if hashlib.sha256(blob).hexdigest() != model.sha256:
        print(f"Checksum mismatch for {model.key}", file=sys.stderr)
        return False

    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.replace(dest)
    print(f"    saved {dest.name} ({human(len(blob))})")
    print(f"    sha256 {sha256_of(dest)}")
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
                    choices=["default", "fast", "accurate", "all"],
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
    print("  ./build/bin/kinetica_overlay <video.mp4> out.mp4 \\")
    print(f"      --detector {out}/{wanted[0].filename} \\")
    print(f"      --pose {out}/movenet_thunder.onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
