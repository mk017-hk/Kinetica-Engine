"""Turn a GEM-X Body Motion result into joints, checks and a review video.

Usage: compare.py RESULT.pt SOMA_ASSETS CROP_30FPS.mp4 OUT_DIR

Writes:
  joints_world.npy   [T,77,3] metres, Y up (GEM-X world frame)
  joints_cam.npy     [T,77,3] metres, OpenCV camera frame of the crop video
  report.json        reprojection error, bone-length stability, foot facts
  review.mp4         crop with re-projected joints | side view | top view
"""
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

from gem.inference.postprocess import select_motion_result
from gem.motion.geometry import MotionGeometry
from gem.motion.postprocess.api import ieee_geometry

result_path, soma, crop_video, out_dir = sys.argv[1:5]
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)

result = torch.load(result_path, map_location="cpu", weights_only=False)
processed = select_motion_result(result, None)
was_processed = bool(processed.get("postprocessing"))
geometry = MotionGeometry(soma, device="cpu")

with torch.no_grad():
    cam = geometry(processed["pred_soma_params_incam"])["joints"][0].numpy()
    with ieee_geometry() if was_processed else nullcontext():
        world = geometry(processed["pred_soma_params_global"])["joints"][0].numpy()
np.save(out / "joints_cam.npy", cam)
np.save(out / "joints_world.npy", world)
T = cam.shape[0]
K = torch.as_tensor(processed["conditions"]["K_fullimg"]).cpu().numpy()[0]
K = K[0] if K.ndim == 3 else K
print("frames", T, "postprocessed", was_processed, "K", np.round(K, 1).tolist())

# Body bones in SOMA-77 index space (no fingers).
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
         (3, 11), (11, 12), (12, 13), (13, 14), (3, 39), (39, 40), (40, 41), (41, 42),
         (0, 67), (67, 68), (68, 69), (69, 70), (70, 71),
         (0, 72), (72, 73), (73, 74), (74, 75), (75, 76)]
LEFT = {11, 12, 13, 14, 67, 68, 69, 70, 71}

def project(p):
    z = np.maximum(p[..., 2:3], 1e-6)
    uv = (p[..., :2] / z) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv

# --- checks --------------------------------------------------------------
report = {"frames": int(T), "fps": 30, "postprocessed": was_processed}
lengths = np.array([[np.linalg.norm(world[t, a] - world[t, b]) for a, b in BONES] for t in range(T)])
report["bone_length_max_change_mm"] = float(1000 * (lengths.max(0) - lengths.min(0)).max())
report["standing_height_m"] = float(np.median(world[:, 7, 1] - world[:, [71, 76], 1].min(1)))

obs = processed["conditions"].get("kp2d_native77")
if obs is None and "obs" in processed["conditions"]:
    obs = None
if obs is not None:
    obs = torch.as_tensor(obs).cpu().numpy()[0]           # [T,77,3] x,y,conf
    uv = project(cam)
    body = [i for i in range(77) if not (15 <= i <= 38 or 43 <= i <= 66)]
    err = np.linalg.norm(uv[:, body] - obs[:, body, :2], axis=-1)
    good = obs[:, body, 2] > 0.5
    report["reprojection_px_median"] = float(np.median(err[good]))
    report["reprojection_px_p95"] = float(np.percentile(err[good], 95))
else:
    uv = project(cam)

# Foot behaviour on the ground (world Y up): sliding speed while planted.
up = world[..., 1]
ground = up[:, [69, 70, 74, 75]].min()
slides = []
for heel, toe in ((69, 70), (74, 75)):
    planted = (np.minimum(up[:, heel], up[:, toe]) - ground) < 0.03
    v = np.linalg.norm(np.diff(world[:, toe][:, [0, 2]], axis=0), axis=-1) * 30
    both = planted[1:] & planted[:-1]
    if both.any():
        slides.append(float(np.median(v[both])))
report["planted_toe_speed_m_s_median"] = slides
travel = world[-1, 0, [0, 2]] - world[0, 0, [0, 2]]
report["hips_travel_m"] = float(np.linalg.norm(travel))
json.dump(report, open(out / "report.json", "w"), indent=2)
print(json.dumps(report, indent=2))

# --- review video ----------------------------------------------------------
S = 540
cap = cv2.VideoCapture(crop_video)
writer = cv2.VideoWriter(str(out / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (3 * S, S + 60))
ink, mint, sky, amber = (26, 19, 13), (193, 236, 81), (248, 186, 93), (81, 198, 255)

# A fixed oblique camera for the world view, centred on the hips' average path.
centre = world[:, 0].mean(0)
yaw = np.deg2rad(35)
right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
fwd = np.array([np.sin(yaw), 0, np.cos(yaw)])
upv = np.array([0, 1, 0])
tilt = np.deg2rad(15)
up_s = np.cos(tilt) * upv + np.sin(tilt) * fwd
span = max(2.4, np.ptp(world[:, 0, [0, 2]], axis=0).max() + 1.6)
ppm_side = S / span

def side(p):
    q = p - [centre[0], ground, centre[2]]
    return np.stack([S / 2 + ppm_side * q[..., :] @ right, S * 0.82 - ppm_side * q[..., :] @ up_s], -1)

def top(p):
    q = p - centre
    return np.stack([S / 2 + ppm_side * q[..., 0], S / 2 + ppm_side * q[..., 2]], -1)

def draw(img, pts, colour_l=sky, colour_r=mint, r=3, w=3):
    for a, b in BONES:
        c = colour_l if (a in LEFT or b in LEFT) else colour_r
        pa, pb = tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int))
        cv2.line(img, pa, pb, ink, w + 2, cv2.LINE_AA)
        cv2.line(img, pa, pb, c, w, cv2.LINE_AA)
    for i in set(sum(BONES, ())):
        cv2.circle(img, tuple(np.round(pts[i]).astype(int)), r, amber, -1, cv2.LINE_AA)

def grid(img, project_fn):
    for k in np.arange(-6, 6.01, 0.5):
        a = project_fn(np.array([[centre[0] + k, ground, centre[2] - 6], [centre[0] + k, ground, centre[2] + 6]]))
        b = project_fn(np.array([[centre[0] - 6, ground, centre[2] + k], [centre[0] + 6, ground, centre[2] + k]]))
        for s in (a, b):
            cv2.line(img, tuple(np.round(s[0]).astype(int)), tuple(np.round(s[1]).astype(int)), (72, 55, 41), 1, cv2.LINE_AA)

for t in range(T):
    ok, frame = cap.read()
    if not ok:
        print("video ended at", t)
        break
    h, w = frame.shape[:2]
    left = frame.copy()
    draw(left, uv[t], r=3, w=2)
    left = cv2.resize(left, (S, S))
    mid = np.full((S, S, 3), (40, 31, 23), np.uint8)
    grid(mid, side)
    trail = side(world[: t + 1, 0] * [1, 0, 1] + [0, ground, 0])
    for i in range(1, len(trail)):
        cv2.line(mid, tuple(np.round(trail[i - 1]).astype(int)), tuple(np.round(trail[i]).astype(int)), (108, 88, 66), 2, cv2.LINE_AA)
    draw(mid, side(world[t]))
    right_p = np.full((S, S, 3), (40, 31, 23), np.uint8)
    grid(right_p, lambda p: top(p))
    path = top(world[: t + 1, 0])
    for i in range(1, len(path)):
        cv2.line(right_p, tuple(np.round(path[i - 1]).astype(int)), tuple(np.round(path[i]).astype(int)), amber, 2, cv2.LINE_AA)
    draw(right_p, top(world[t]), r=2, w=2)
    canvas = np.full((S + 60, 3 * S, 3), ink, np.uint8)
    canvas[60:, :S], canvas[60:, S:2 * S], canvas[60:, 2 * S:] = left, mid, right_p
    for x, label in ((14, "BROADCAST + GEM-X JOINTS"), (S + 14, "3D  SIDE"), (2 * S + 14, "3D  TOP  (0.5 m grid)")):
        cv2.putText(canvas, label, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (244, 245, 234), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{t / 30:.2f} s", (3 * S - 110, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (188, 169, 152), 1, cv2.LINE_AA)
    writer.write(canvas)
writer.release()
print("wrote", out / "review.mp4")
