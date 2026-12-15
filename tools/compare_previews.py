"""Check a performance change against a reference preview of the same clip."""
import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compare(reference, candidate):
    frames = calibrated = lifts = 0
    with (reference / "frames.jsonl").open(encoding="utf-8") as old, \
         (candidate / "frames.jsonl").open(encoding="utf-8") as new:
        for a, b in zip_longest(old, new):
            if a is None or b is None:
                raise ValueError("Different frame counts")
            before, after = json.loads(a), json.loads(b)
            # Only a pre-replay reference lacks these additional fields.
            if "preview_schema" not in before:
                for name in ("preview_schema", "width", "height", "fps", "pitch_to_image"):
                    after.pop(name, None)
                for player in after["players"]:
                    player.pop("coco17_xy_score", None)
            if before != after:
                keys = [k for k in before.keys() | after.keys()
                        if k not in before or k not in after or before[k] != after[k]]
                raise ValueError(f"Different measurements at frame {before['frame']}: {keys}")
            frames += 1
            calibrated += before["calibrated"]
            lifts += len(before["players"])
    if not frames:
        raise ValueError("No measurements")
    expected = digest(reference / "preview.mp4")
    if expected != digest(candidate / "preview.mp4"):
        raise ValueError("Video files differ. Compare with the same encoder and settings.")
    return dict(frames=frames, calibrated=calibrated, lifts=lifts, identical_video_sha256=expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
