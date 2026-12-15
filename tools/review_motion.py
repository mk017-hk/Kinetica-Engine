"""Private frame-by-frame review of the saved SOMA joints and an assisted ball track."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from rig import native, skin

WHITE = (241, 247, 249)
MINT = (182, 245, 91)
GOLD = (69, 205, 255)
DIM = (175, 173, 157)
DARK = (27, 23, 15)


def label(canvas, text, xy, color=WHITE, size=.55):
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def review(video, record, track, output):
    source, scale = native.read_record(record)
    frames = source["frames"]
    balls = track["ball_samples"]
    if (track["size_factor"] != scale or track["fps"] != source["video"]["fps"]
            or [b["frame"] for b in balls] != [f["frame"] for f in frames]):
        raise ValueError("Track and motion do not match")
    _, centre, rot = skin.read_body(source, scale)
    roots = np.asarray(track["root_local_m"])
    boxes = np.array([f["box_px"] for f in frames])
    # Include the incoming pass even when the player is far from the ball.
    pixels = np.asarray([b["centre_px"] for b in balls])
    lo = np.minimum(boxes[:, :2], pixels - 12)
    hi = np.maximum(boxes[:, 2:], pixels + 12)
    mid = gaussian_filter1d((boxes[:, :2] + boxes[:, 2:]) / 2, 2, axis=0)
    half = np.maximum(108, (hi - lo).max(axis=1) / 2 + 28)
    half = np.ceil(np.maximum(half, gaussian_filter1d(half, 2))).astype(int)
    centres = np.clip(mid, hi + 16 - half[:, None], lo - 16 + half[:, None])
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, frames[0]["frame"]):
        raise ValueError("Cannot seek video")
    if output.exists():
        raise ValueError("Choose a new review path")
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), track["fps"], (1280, 608))
    if not writer.isOpened():
        raise ValueError("Cannot create MP4")
    try:
        for i, (f, row, b) in enumerate(zip(frames, record["frames"], balls, strict=True)):
            ok, img = capture.read()
            if not ok or img.shape[:2] != (source["video"]["height"], source["video"]["width"]):
                raise ValueError("Missing frame or wrong video dimensions")
            if "pts_ms" in f and abs(capture.get(cv2.CAP_PROP_POS_MSEC) - f["pts_ms"]) > .5:
                raise ValueError("Video timestamp mismatch")
            cam = f["camera"]
            pitch = row["placement"]
            q = np.asarray(f["joints_cam_m"])
            if pitch:
                q = (np.asarray(pitch["joints_pitch_m"]) - cam["xyz_m"]) @ np.asarray(
                    cam["world_to_camera"]).reshape(3, 3).T
            ball = (np.asarray(b["position_m"]) - roots[i] + centre[i]) @ rot[i].T
            width = 2 * half[i]
            if width > min(img.shape[:2]):
                raise ValueError("Player and ball are too far apart for a square view")
            zoom = 432 / width
            x, y = np.rint(centres[i] - half[i]).astype(int)
            x, y = np.clip([x, y], 0, [img.shape[1] - width, img.shape[0] - width])
            crop = cv2.resize(img[y:y + width, x:x + width], (432, 432))
            view = crop.copy()

            def project(points):
                uv = points[..., :2] / points[..., 2:] * cam["focal_px"] + cam["principal_px"]
                return np.rint(zoom * (uv - [x, y])).astype(int)

            joints = project(q)
            for j, parent in enumerate(native.PARENTS):
                if parent >= 0:
                    cv2.line(view, joints[parent], joints[j], DARK, 4, cv2.LINE_AA)
                    cv2.line(view, joints[parent], joints[j], MINT, 2, cv2.LINE_AA)
            for j, point in enumerate(joints):
                cv2.circle(view, point, 3 if j in skin.SOURCE else 1, WHITE, -1, cv2.LINE_AA)
            ring = project(ball)
            radius = round(10.5 * zoom)
            if (np.any(ring < radius + 1) or np.any(ring >= 431 - radius)
                    or np.any(joints < 3) or np.any(joints >= 429)):
                raise ValueError(f"Review crop clips the ball or a joint at {f['frame']}")
            cv2.circle(view, ring, radius, GOLD, 2, cv2.LINE_AA)
            observed = np.rint(zoom * (np.asarray(b["centre_px"]) - [x, y])).astype(int)
            cv2.drawMarker(view, observed, DARK, cv2.MARKER_CROSS, 11, 3)
            cv2.drawMarker(view, observed, WHITE, cv2.MARKER_CROSS, 9, 1)
            canvas = np.full((608, 1280, 3), DARK, np.uint8)
            canvas[100:532, 24:456] = crop
            canvas[100:532, 472:904] = view
            label(canvas, "KINETICA    /    MOTION REVIEW", (24, 40), MINT, .74)
            label(canvas, f"Source frame   {f['frame']}     /     {track['fps']:g} fps", (936, 40))
            label(canvas, "01    MATCH FOOTAGE", (24, 82), DIM)
            label(canvas, "02    PROJECTED JOINTS   +   BALL", (472, 82), DIM)
            label(canvas, "03    FRAME CHECK", (936, 82), DIM)
            label(canvas, "Pitch placement" if pitch else "Camera estimate only", (936, 145),
                  MINT if pitch else GOLD, .77)
            label(canvas, "77 source joints    /    22 on rig", (936, 183))
            label(canvas, "Max change after placement", (936, 240), DIM)
            change = f"{max(pitch['shift_from_model_px']):.2f} px" if pitch else "No pitch position"
            label(canvas, change, (936, 276), WHITE, .73)
            label(canvas, "Ball correction", (936, 338), DIM)
            label(canvas, f"{100*np.linalg.norm(b['adjustment_m']):.1f} cm", (936, 376), GOLD, .77)
            hint = f["frame"] in track["estimated_touch_frames"]
            label(canvas, "Manual touch hint" if hint else "No touch hint", (936, 420), GOLD if hint else WHITE)
            label(canvas, "Ball uses hand labels.", (936, 488), DIM)
            label(canvas, "Depth is estimated.", (936, 514), DIM)
            label(canvas, "Green    Joint estimates", (24, 577), MINT)
            label(canvas, "Ring    Fitted ball", (472, 577), GOLD)
            label(canvas, "+    Image match", (704, 577))
            label(canvas, f"{i+1:03}    /    {len(frames):03}", (1110, 577), DIM)
            writer.write(canvas)
    finally:
        writer.release()
        capture.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("video", "motion_record", "track", "output"):
        ap.add_argument(arg, type=Path)
    a = ap.parse_args()
    review(a.video, json.loads(a.motion_record.read_text(encoding="utf-8")),
           json.loads(a.track.read_text(encoding="utf-8")), a.output)
