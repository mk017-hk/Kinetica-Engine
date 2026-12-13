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
    python3 tools/download_models.py --verify        # re-check existing files

No account, API key or payment is required for any of these.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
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
    notes: str = ""
    # For archives: the path inside the zip to extract.
    zip_member_suffix: str | None = None
    profiles: tuple[str, ...] = field(default_factory=lambda: ("default",))
    commercial_ok: bool = True


# --------------------------------------------------------------------------
# Detection: Megvii YOLOX, Apache-2.0, trained on COCO.
# COCO annotations are CC-BY-4.0; the images carry their own Flickr terms.
# This is the standard arrangement for detection weights.
# --------------------------------------------------------------------------
YOLOX_BASE = "https://huggingface.co/hr16/yolox-onnx/resolve/main"

# --------------------------------------------------------------------------
# 2D pose: RTMPose from OpenMMLab, Apache-2.0 weights.
# NOTE the training data caveat recorded below.
# --------------------------------------------------------------------------
RTM_BASE = ("https://huggingface.co/Tau-J/RTMPose/resolve/main"
            "/rtmposev1/onnx_sdk")

MODELS: list[Model] = [
    Model(
        key="yolox-tiny",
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
        key="rtmpose-t",
        filename="rtmpose_t_body7_256x192.onnx",
        url=f"{RTM_BASE}/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
        zip_member_suffix="rtmpose_onnx/rtmpose-t_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504/end2end.onnx",
        licence="Apache-2.0 (weights)",
        training_data="body7: COCO + AI Challenger + CrowdPose + MPII + "
                      "sub-JHMDB + Halpe + PoseTrack18",
        source="OpenMMLab MMPose, mirrored at Tau-J/RTMPose",
        role="2D pose (COCO-17, SimCC output)",
        notes="SEE MODELS.md: body7 mixes datasets with research-only terms.",
        profiles=("fast", "all"),
        commercial_ok=False,
    ),
    Model(
        key="rtmpose-s",
        filename="rtmpose_s_body7_256x192.onnx",
        url=f"{RTM_BASE}/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        zip_member_suffix="end2end.onnx",
        licence="Apache-2.0 (weights)",
        training_data="body7: COCO + AI Challenger + CrowdPose + MPII + "
                      "sub-JHMDB + Halpe + PoseTrack18",
        source="OpenMMLab MMPose, mirrored at Tau-J/RTMPose",
        role="2D pose (COCO-17, SimCC output)",
        notes="SEE MODELS.md: body7 mixes datasets with research-only terms.",
        profiles=("default", "all"),
        commercial_ok=False,
    ),
    Model(
        key="rtmpose-m",
        filename="rtmpose_m_body7_256x192.onnx",
        url=f"{RTM_BASE}/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        zip_member_suffix="end2end.onnx",
        licence="Apache-2.0 (weights)",
        training_data="body7: COCO + AI Challenger + CrowdPose + MPII + "
                      "sub-JHMDB + Halpe + PoseTrack18",
        source="OpenMMLab MMPose, mirrored at Tau-J/RTMPose",
        role="2D pose (COCO-17, SimCC output)",
        notes="SEE MODELS.md: body7 mixes datasets with research-only terms.",
        profiles=("accurate", "all"),
        commercial_ok=False,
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


def extract_onnx(archive: bytes, suffix: str | None) -> bytes:
    """Pull the ONNX file out of an MMDeploy SDK zip."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".onnx")]
        if not names:
            raise RuntimeError("archive contains no .onnx file")
        if suffix:
            exact = [n for n in names if n.endswith(suffix)]
            if exact:
                names = exact
        # Prefer the end2end graph when several are present.
        names.sort(key=lambda n: (not n.endswith("end2end.onnx"), len(n)))
        return zf.read(names[0])


def download(model: Model, dest_dir: Path, force: bool) -> bool:
    dest = dest_dir / model.filename
    if dest.exists() and not force:
        print(f"  = {model.key:<12} already present ({human(dest.stat().st_size)})")
        return True

    print(f"  ↓ {model.key:<12} {model.url.rsplit('/', 1)[-1]}")
    try:
        blob = fetch(model.url)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"    FAILED: {exc}", file=sys.stderr)
        return False

    try:
        if model.url.endswith(".zip"):
            blob = extract_onnx(blob, model.zip_member_suffix)
    except Exception as exc:  # noqa: BLE001 - report and continue
        print(f"    FAILED to extract: {exc}", file=sys.stderr)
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
        flag = "" if m.commercial_ok else "   [!] see MODELS.md before shipping"
        print(f"\n  {m.key}  ({m.role}){flag}")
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
                    help="print sha256 of each present model and exit")
    args = ap.parse_args()

    if args.list:
        list_models()
        return 0

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.verify:
        print(f"\nModels in {out}:")
        any_found = False
        for m in MODELS:
            p = out / m.filename
            if p.exists():
                any_found = True
                print(f"  {m.filename}\n    {human(p.stat().st_size)}  sha256 {sha256_of(p)}")
        if not any_found:
            print("  (none)")
        return 0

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

    if any(not m.commercial_ok for m in wanted):
        print(
            "\n  [!] LICENCE WARNING\n"
            "      The RTMPose 'body7' checkpoints are Apache-2.0 as weights, but\n"
            "      they were trained on a mix that includes datasets with\n"
            "      research-only terms (AI Challenger, MPII, PoseTrack18, Halpe).\n"
            "      They are fine for development and evaluation. Before shipping\n"
            "      commercially, swap in a checkpoint trained only on data that\n"
            "      permits it. See MODELS.md."
        )

    if ok != len(wanted):
        return 1

    print("\nNext:")
    print("  ./build/bin/kinetica_overlay <video.mp4> out.mp4 \\")
    print(f"      --detector {out}/yolox_s_coco.onnx \\")
    print(f"      --pose {out}/rtmpose_s_body7_256x192.onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
