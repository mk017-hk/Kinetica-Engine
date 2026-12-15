"""Run a measured Kinetica preview followed by GEM-X and a checked replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def check_cuda():
    """Exercise an actual GPU kernel before decoding or running the first stage."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation")
    # A CUDA build can detect a newer GPU even when it lacks compatible kernels.
    x = torch.ones((128, 128), device="cuda")
    if (x @ x).min().item() != 128:
        raise RuntimeError("CUDA calculation failed")
    props = torch.cuda.get_device_properties(0)
    return {"gpu": props.name, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "vram_gib": round(props.total_memory / 1024**3, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--preview", type=Path, required=True, help="kinetica_preview executable")
    seed = p.add_mutually_exclusive_group(required=True)
    seed.add_argument("--seed", help="frame:local_id from the measured clip")
    seed.add_argument("--seed-px", help="frame:x,y near the player's centre in the source")
    p.add_argument("--first", type=int, help="first motion frame within the measured range")
    p.add_argument("--last", type=int, help="last motion frame within the measured range")
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--frames", required=True, type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                   help="GEM-X device. CUDA also requires both ONNX sessions to use CUDA.")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--frame-cache-mb", type=int, default=1024)
    p.add_argument("--feature-cache", type=Path)
    p.add_argument("--measurements", type=Path, help="Reuse a first pass for exactly this range")
    p.add_argument("--body-only", action="store_true",
                   help="Generate 77-joint motion even when the pitch cannot be calibrated")
    p.add_argument("--player-model", type=Path, help="Optional Kinetica rigged GLB for C2 playback")
    args = p.parse_args()
    if args.body_only and not args.seed_px:
        p.error("body-only reconstruction requires --seed-px in original video pixels")
    if args.player_model and not args.player_model.is_file():
        p.error("player model not found")
    if args.start < 0 or args.frames < 8 or not 1 <= args.workers <= 32:
        p.error("need a nonnegative start, at least eight frames and 1-32 workers")
    first_frame = args.start if args.first is None else args.first
    last_frame = args.start + args.frames - 1 if args.last is None else args.last
    if (first_frame < args.start or last_frame >= args.start + args.frames or
            last_frame - first_frame + 1 < 8):
        p.error("motion must span at least eight frames within the measured range")
    if args.frame_cache_mb < 0 or (args.batch_size is not None and args.batch_size < 1):
        p.error("need a nonnegative frame cache and positive batch size")
    try:
        frame = int((args.seed or args.seed_px).split(":")[0])
    except (ValueError, AttributeError):
        p.error("invalid seed frame")
    if not args.start <= frame < args.start + args.frames:
        p.error("seed frame is outside the measured range")
    if not args.preview.is_file() or not args.video.is_file():
        p.error("video or preview executable not found")
    if args.output.exists():
        p.error("choose a new output directory")
    timings = {}
    info = check_cuda() if args.device == "cuda" else {"gemx": "cpu"}
    print(info, flush=True)
    out = args.output.resolve()
    exe = str(args.preview.resolve())
    video = str(args.video.resolve())
    common = ["--start", str(args.start), "--frames", str(args.frames),
              "--workers", str(args.workers)]
    out.mkdir(parents=True)

    def run(name, *command):
        before = time.perf_counter()
        subprocess.run(command, cwd=ROOT, check=True)
        timings[name] = round(time.perf_counter() - before, 3)
        print(f"{name} took {timings[name]} s", flush=True)
        (out / "timing.json").write_text(json.dumps(
            {"environment": info, "completed_seconds": timings}, indent=2), encoding="utf-8")

    if args.measurements:
        first = args.measurements.resolve()
        with first.open(encoding="utf-8") as stream:
            for i in range(args.frames):
                row = json.loads(next(stream, "null"))
                if (not row or row.get("preview_schema") != 1 or "motion" in row or
                        row.get("frame") != args.start + i):
                    raise ValueError("First-pass measurements must cover exactly this range")
            if stream.read().strip():
                raise ValueError("First-pass measurements extend beyond the requested range")
    else:
        first = out / "measurements" / "frames.jsonl"
        providers = ["--device", "cuda"] if args.device == "cuda" else []
        if args.body_only:
            providers += ["--measure", "body"]
        run("measure", exe, video, first.parent, *common, "--video", "off", *providers)

    motion = out / "motion.json"
    batch = ["--batch-size", str(args.batch_size)] if args.batch_size is not None else []
    cache = (args.feature_cache or out / "features").resolve()
    target = ["--seed", args.seed] if args.seed else ["--seed-px", args.seed_px]
    if args.body_only:
        target.append("--body-only")
    run("motion", sys.executable, ROOT / "tools/kinetica_gemx.py", video, first, motion,
        *target, "--first", str(first_frame), "--last", str(last_frame),
        "--device", args.device, "--feature-cache", cache,
        "--frame-cache-mb", str(args.frame_cache_mb), *batch)
    # The body renderer checks the motion fingerprints against the original
    # video itself. Pitch replay additionally needs first-pass camera records.
    if args.body_only:
        doc = json.loads(motion.read_text(encoding="utf-8"))
        if not doc.get("body_only") or [row["frame"] for row in doc["frames"]] != list(range(first_frame, last_frame+1)):
            raise ValueError("Player track did not cover the requested span. Inspect motion.json for tracking gaps.")
        playback = ["--workers", str(args.workers)]
    else:
        playback = [*common, "--reuse", first]
    if args.player_model:
        playback += ["--player-model", args.player_model.resolve()]
    run("render", exe, video, out / "result", *playback, "--motion", motion)
    run("check", sys.executable, ROOT / "tools/check_preview.py", out / "result", "--motion", motion)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Kinetica preview stopped: {error}")
