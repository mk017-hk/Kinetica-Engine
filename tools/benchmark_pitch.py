#!/usr/bin/env python3
"""Paired cold-start calibration benchmark. Requires Python OpenCV for sampling.

Use the original and current kinetica_pitch binaries on the same lossless
frames. Keep the review directory private. It contains source imagery.
"""

import argparse
import csv
from pathlib import Path
import re
import subprocess
import tempfile


def sample(video, directory, count):
    import cv2

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total < count or count < 1:
        raise ValueError("Check the video and sample count")
    files = []
    for i in range(count):
        n = i * total // count
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, n):
            raise RuntimeError(f"Cannot seek to frame {n}")
        ok, image = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != n + 1:
            raise RuntimeError(f"Cannot read frame {n}")
        path = directory / f"{n:06}.png"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Cannot write {path}")
        files.append(path)
    cap.release()
    return files


def run(binary, files, directory):
    directory.mkdir()
    lines = []
    for i in range(0, len(files), 10):
        result = subprocess.run(
            [binary, *files[i:i+10], "--calibrate", "--out", directory],
            capture_output=True, check=True, text=True,
        )
        lines.append(result.stdout)
    log = "".join(lines)
    (directory / "results.txt").write_text(log, encoding="utf-8")
    return parse(log)


def parse(log):
    rows = {}
    for line in log.splitlines():
        frame = re.match(r"^(\d+)\s+(OK|rejected)\s+grass", line)
        if frame:
            key = int(frame[1])
            if key in rows:
                raise ValueError(f"Duplicate frame {key}")
            rows[key] = [0, "", line.split("ms")[-1].strip() or None]
        elif line.strip().startswith("calibrated: err"):
            rows[key] = [1, float(line.split()[2]), ""]
        elif line.strip().startswith("not calibrated:"):
            rows[key][2] = line.split("not calibrated: ", 1)[1]
    if any(row[2] is None for row in rows.values()):
        raise ValueError("Missing calibration result")
    return rows


def report(before, after, frames, output):
    if sorted(before) != frames or sorted(after) != frames:
        raise ValueError("Both runs must report every sampled frame")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "old_ok", "old_model_px", "old_reason",
                         "new_ok", "new_model_px", "new_reason"])
        for frame in frames:
            writer.writerow([frame, *before[frame], *after[frame]])
    for name, results in [("original", before), ("correspondences", after)]:
        accepted = [v[1] for v in results.values() if v[0]]
        print(f"{name} accepted {len(accepted)} of {len(frames)}")
    print("Newly accepted", [f for f in frames if after[f][0] and not before[f][0]])
    print("Lost", [f for f in frames if before[f][0] and not after[f][0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=150)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        files = sample(args.video, Path(tmp), args.count)
        before = run(args.original.resolve(), files, args.output / "original")
        after = run(args.current.resolve(), files, args.output / "current")
        report(before, after, [int(p.stem) for p in files], args.output / "comparison.csv")


if __name__ == "__main__":
    main()
