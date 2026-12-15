"""Compare two real preview logs against turf patches, independently of the tracker.

The old and new logs may use different frame numbering. Their decoded image
fingerprints must agree at every position. Supply the video used for the new log.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from kinetica_gemx import normalised


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or any(r["frame"] != rows[0]["frame"] + i for i, r in enumerate(rows)):
        raise ValueError("Need consecutive preview frames")
    return rows


def plane(cam):
    """Physical camera projection for Z=0. Exclude the free-form line polish."""
    f, (x, y) = cam["focal_px"], cam["principal_px"]
    r = np.array(cam["world_to_camera"]).reshape(3, 3)
    return np.array([[f, 0, x], [0, f, y], [0, 0, 1]]) @ np.column_stack(
        (r[:, :2], -r @ cam["xyz_m"]))


def patches(before, now):
    """Independent, integer-pixel, normalised template matches on an offset grid."""
    a, mask = before
    b, mask2 = now
    src, dst = [], []
    for y in range(74, a.shape[0] - 50, 109):
        for x in range(62, a.shape[1] - 50, 143):
            if not mask[y, x]:
                continue
            tile = a[y-14:y+15, x-14:x+15]
            if tile.std() < 1.5:
                continue
            score = cv2.matchTemplate(b[y-46:y+47, x-46:x+47], tile, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(score)
            if best < .70 or min(u, v) <= 0 or max(u, v) >= 64:
                continue
            px, py = x + u - 32, y + v - 32
            if not mask2[py, px]:
                continue
            src.append([x, y, 1])
            dst.append([px, py])
    return np.asarray(src), np.asarray(dst)


def statistics(values):
    if not values:
        return {"count": 0}
    return dict(count=len(values), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), worst=float(max(values)))


def summary(rows):
    accepted = [r for r in rows if r["calibrated"]]
    counts = Counter(r.get("camera_source", "refused" if not r["calibrated"]
                           else "line_tracked" if r["continued"] else "direct") for r in rows)
    return dict(counts=dict(counts), accepted=len(accepted),
                marking_error_px=statistics([r["marking_error_px"] for r in accepted]),
                cuts=[r["frame"] for r in rows if r["cut"]])


def compare(path, before, after):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, after[0]["frame"]):
        raise ValueError("Cannot seek video")
    last = None
    pairs = []
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        ok, img = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - new["pts_ms"]) > 0.5:
            raise ValueError("Wrong decoder time")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
        saved = np.frombuffer(bytes.fromhex(new["fingerprint"]), np.uint8)
        # Two decoder libraries can disagree on luma levels. Compare their
        # normalised thumbnails with the GEM-X alignment threshold. Require
        # identical raw fingerprints between both C++ preview runs.
        distance = normalised(thumb.ravel().astype(float)) - normalised(saved.astype(float))
        if old["fingerprint"] != new["fingerprint"] or np.sqrt(np.mean(distance**2)) > 0.5:
            raise ValueError(f"Wrong image at {new['frame']}")
        mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (25, 30, 25), (95, 255, 255))
        current = gray, cv2.erode(mask, np.ones((31, 31), np.uint8))
        if last is not None and not old["cut"] and not new["cut"]:
            src, dst = patches(last, current)
            row = dict(frame=new["frame"], matches=len(src))
            for key, rows in (("before", before), ("after", after)):
                a, b = rows[i-1], rows[i]
                if a["calibrated"] and b["calibrated"] and len(src) >= 8:
                    transform = plane(b["camera"]) @ np.linalg.inv(plane(a["camera"]))
                    q = src @ transform.T
                    distances = np.linalg.norm(q[:, :2] / q[:, 2:] - dst, axis=1)
                    row[key] = float(np.median(distances))
            pairs.append(row)
        last = current
    cap.release()
    shared = [p for p in pairs if "before" in p and "after" in p]
    result = {"before": summary(before), "after": summary(after)}
    for key in result:
        result[key]["paired_grass_error_px"] = statistics([p[key] for p in shared])
        result[key]["all_grass_error_px"] = statistics([p[key] for p in pairs if key in p])
    result["lost_frames"] = [b["frame"] for a,b in zip(before,after)
                             if a["calibrated"] and not b["calibrated"]]
    result["pairs"] = pairs
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "before", "after", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.video, load(args.before), load(args.after))
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k != "pairs"}, indent=2))
