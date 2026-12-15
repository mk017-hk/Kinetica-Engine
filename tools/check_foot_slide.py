#!/usr/bin/env python3
"""Why does a planted foot slide? Compare the foot with the grass around it.

For every pair of consecutive frames where GEM-X says the same foot is
planted and both frames have a calibrated camera, this measures three pixel
motions at that foot:

  foot    - GEM-X's foot (its 3D joint seen through its camera),
  camera  - a point on the grass under the foot, carried from one frame to
            the next by the two calibrated cameras,
  grass   - how the grass around the foot actually moves in the video
            (optical flow outside the player's box).

A truly planted foot moves exactly like the grass. If `foot` matches `grass`
but `camera` does not, the camera fit is what makes the foot slide on the
pitch. Needs numpy and OpenCV (the GEM-X environment has both).

  python tools/check_foot_slide.py VIDEO FRAMES_JSONL MOTION_JSON
"""
import argparse
import json
import sys

import cv2
import numpy as np

FEET = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")


def project(cam, p):
    f, (cx, cy) = cam["focal_px"], cam["principal_px"]
    return np.array([f * p[0] / p[2] + cx, f * p[1] / p[2] + cy])


def rotation(cam):
    return np.array(cam["world_to_camera"]).reshape(3, 3)


def on_grass(cam, pixel):
    """The point on the grass (z = 0) seen at this pixel."""
    f, (cx, cy) = cam["focal_px"], cam["principal_px"]
    ray = rotation(cam).T @ np.array([(pixel[0] - cx) / f, (pixel[1] - cy) / f, 1.0])
    centre = np.array(cam["xyz_m"])
    return centre + (-centre[2] / ray[2]) * ray


def to_pixel(cam, world):
    return project(cam, rotation(cam) @ (world - np.array(cam["xyz_m"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("frames_jsonl", help="frames.jsonl from kinetica_preview")
    ap.add_argument("motion_json", help="motion.json from tools/kinetica_gemx.py")
    ap.add_argument("--use-preview-cameras", action="store_true",
                    help="Use new preview cameras on the original planted pairs, keeping original foot pixels")
    args = ap.parse_args(argv)

    motion = json.load(open(args.motion_json, encoding="utf-8"))
    frames = {f["frame"]: f for f in motion["frames"]}
    joint = {n: i for i, n in enumerate(motion["joint_names"])}
    pts, cameras = {}, {}
    with open(args.frames_jsonl, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            pts[row["frame"]] = row.get("pts_ms")
            if row["calibrated"]:
                cameras[row["frame"]] = row["camera"]

    pairs = []
    for a in sorted(frames):
        A, B = frames[a], frames.get(a + 1)
        if B is None or not (A["camera"]["calibrated"] and B["camera"]["calibrated"]):
            continue
        for slot, name in enumerate(motion["contact_joints"]):
            if name in FEET and min(A["contact_prob"][slot], B["contact_prob"][slot]) >= 0.5:
                pairs.append((a, name))
    if args.use_preview_cameras:
        total = len(pairs)
        pairs = [(a, name) for a, name in pairs if a in cameras and a+1 in cameras]
        print(f"New camera coverage on original planted pairs: {len(pairs)} of {total}")
    if not pairs:
        print("no consecutive calibrated frames with the same foot planted", file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.video)
    first, last = min(a for a, _ in pairs), max(a for a, _ in pairs) + 1
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    grey = {}
    for n in range(first, last + 1):
        ok, image = capture.read()
        if not ok or pts.get(n) is None or abs(capture.get(cv2.CAP_PROP_POS_MSEC) - pts[n]) > 1e-6:
            print(f"frame {n} does not decode to the preview's timestamp; refusing", file=sys.stderr)
            return 1
        grey[n] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows, foot_err, camera_err = {}, [], []
    print("frames        foot           GEM-X foot px   camera px      grass px      foot-grass  camera-grass")
    for a, name in pairs:
        A, B = frames[a], frames[a + 1]
        j = joint[name]
        ua, ub = project(A["camera"], A["joints_cam_m"][j]), project(B["camera"], B["joints_cam_m"][j])
        ca, cb = (cameras[a], cameras[a + 1]) if args.use_preview_cameras else (A["camera"], B["camera"])
        ground = on_grass(ca, ua)
        camera_move = to_pixel(cb, ground) - to_pixel(ca, ground)
        if a not in flows:
            flows[a] = flow_engine.calc(grey[a], grey[a + 1], None)
        x0, y0, x1, y1 = A["box_px"]
        width = x1 - x0
        ys, xs = np.mgrid[int(ua[1]) - 25:int(ua[1]) + 26, int(ua[0] - 1.2 * width):int(ua[0] + 1.2 * width) + 1]
        inside = (ys >= 0) & (ys < grey[a].shape[0]) & (xs >= 0) & (xs < grey[a].shape[1])
        grass_only = inside & ((xs < x0 - 4) | (xs > x1 + 4) | (ys > y1 + 6))
        grass = np.median(flows[a][ys[grass_only], xs[grass_only]], axis=0)
        foot_err.append(np.linalg.norm((ub - ua) - grass))
        camera_err.append(np.linalg.norm(camera_move - grass))
        print(f"{a}->{a + 1}  {name:13s}  {np.round(ub - ua, 1)!s:14s}  {np.round(camera_move, 1)!s:13s}  "
              f"{np.round(grass, 1)!s:12s}  {foot_err[-1]:6.1f}      {camera_err[-1]:6.1f}")
    print(f"\n{len(pairs)} planted-foot steps. Distance from the grass's motion, median (worst):")
    print(f"  GEM-X's foot   {np.median(foot_err):.1f} px ({max(foot_err):.1f})")
    print(f"  calibrated cam {np.median(camera_err):.1f} px ({max(camera_err):.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
