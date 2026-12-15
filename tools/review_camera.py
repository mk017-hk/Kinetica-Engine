"""Review two Kinetica midfield camera logs. Render only accepted physical cameras.

Uses the same 105 x 68 m pitch as the default preview. Optional inputs for a
player crop and assisted ball overlay must refer to the same source video.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_cameras import load, plane, summary


WHITE = (240, 245, 248)
GREY = (174, 170, 156)
MINT = (187, 244, 80)
GOLD = (87, 194, 255)
DARK = (27, 22, 13)


def text(board, value, x, y, color=WHITE, size=.58):
    cv2.putText(board, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def overlay(image, row, color):
    view = cv2.resize(image, (768, 432), interpolation=cv2.INTER_AREA)
    if not row["calibrated"]:
        return view
    h = plane(row["camera"])
    a = np.linspace(0, np.pi * 2, 241)
    for points in (np.stack([np.cos(a), np.sin(a)], axis=1) * 9.15,
                   [[0, -34], [0, 34]], [[-52.5, 34], [52.5, 34]],
                   [[-52.5, -34], [52.5, -34]]):
        q = np.column_stack([points, np.ones(len(points))]) @ h.T
        if np.min(q[:, 2]) <= 0:
            continue
        xy = q[:, :2] / q[:, 2:] * [768 / image.shape[1], 432 / image.shape[0]]
        cv2.polylines(view, [np.rint(xy).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    return view


def render(video, before, after, result, output, motion=None, track=None):
    if output.exists() or len(before) != len(after):
        raise ValueError("Need a new video path and logs of the same length")
    if any(a["fingerprint"] != b["fingerprint"] for a, b in zip(before, after)):
        raise ValueError("Logs differ in decoded images")
    for key, rows in (("before", before), ("after", after)):
        if any(result[key][k] != value for k, value in summary(rows).items()):
            raise ValueError("Camera report differs from the supplied logs")
    if track and not motion:
        raise ValueError("Use --motion for the player crop when supplying --track")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, after[0]["frame"]):
        raise ValueError("Cannot seek the video")
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), after[0]["fps"], (1600, 900))
    if not writer.isOpened():
        raise ValueError("No MP4 writer")
    boxes = {f["frame"]: f["box_px"] for f in motion["frames"]} if motion else {}
    balls = {f["frame"]: f["centre_px"] for f in track["ball_samples"]} if track else {}
    pairs = {p["frame"]: p for p in result["pairs"]}
    try:
        for index, (a, b) in enumerate(zip(before, after)):
            ok, img = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - b["pts_ms"]) > .5:
                raise ValueError("Decoder timing changed")
            frame = b["frame"]
            canvas = np.full((900, 1600, 3), DARK, np.uint8)
            text(canvas, "KINETICA    /    CAMERA REVIEW", 24, 43, MINT, .87)
            text(canvas, f"Source frame {frame}     /     {b['fps']:g} fps", 1255, 42, GREY, .66)
            for x, title, row, color, key in [(24, "BEFORE", a, GOLD, "before"),
                                              (808, "STAGE B", b, MINT, "after")]:
                text(canvas, title, x, 94, color, .72)
                status = "Pitch unavailable"
                if row["calibrated"]:
                    status = f"Markings explained   {100*row['markings_explained']:.1f}%"
                text(canvas, status, x+402, 94, WHITE, .67)
                canvas[114:546, x:x+768] = overlay(img, row, color)
                err = pairs.get(frame, {}).get(key)
                reading = f"{err:.2f} px" if err is not None else "unavailable"
                text(canvas, f"Camera vs grass movement    {reading}", x, 579, WHITE, .63)
            # Draw all accepted frames, including intervals not shared by both methods.
            for y, title, rows, color in [(701, "Before", before, GOLD), (773, "Stage B", after, MINT)]:
                text(canvas, title, 412, y+17, color, .67)
                for j, row in enumerate(rows):
                    x0, x1 = (540 + round(810*k/len(rows)) for k in (j, j+1))
                    canvas[y:y+21, x0:x1] = color if row["calibrated"] else (63, 55, 46)
                text(canvas, f"{sum(r['calibrated'] for r in rows)} / {len(rows)} frames",
                     1380, y+17, WHITE, .61)
            x = 540 + round(810 * (index+.5) / len(after))
            cv2.line(canvas, (x, 687), (x, 807), WHITE, 2)
            text(canvas, "PITCH COVERAGE    /    Grey marks rejected frames", 412, 652, GREY, .62)
            text(canvas, "Coloured lines show the physical camera projection. No pose or foot corrections applied.",
                 412, 859, GREY, .61)
            if frame in boxes:
                box = np.array(boxes[frame]).reshape(2, 2)
                ball = balls.get(frame)
                pts = box if ball is None else np.vstack([box, ball])
                centre = (pts.max(0) + pts.min(0)) / 2
                scale = min(332 / (np.ptp(pts[:, 0]) + 55), 218 / (np.ptp(pts[:, 1]) + 42))
                mat = np.column_stack([np.eye(2)*scale, [166, 109] - scale*centre])
                crop = cv2.warpAffine(img, mat, (332, 218))
                if ball is not None:
                    pt = np.rint(mat @ [*ball, 1]).astype(int)
                    cv2.circle(crop, pt, round(11*scale), GOLD, 2, cv2.LINE_AA)
                canvas[612:830, 24:356] = crop
                text(canvas, "Assisted ball track" if ball else "Source crop", 24, 862, GREY)
            else:
                text(canvas, "No saved player crop", 24, 730, GREY)
            writer.write(canvas)
    finally:
        cap.release()
        writer.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "before", "after", "report", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--motion", type=Path)
    ap.add_argument("--track", type=Path)
    args = ap.parse_args()
    render(args.video, load(args.before), load(args.after), json.loads(args.report.read_text()),
           args.output, json.loads(args.motion.read_text()) if args.motion else None,
           json.loads(args.track.read_text()) if args.track else None)
