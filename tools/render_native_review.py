"""Side-by-side review of C2 and native playback from one preview run (C3).

    python tools/render_native_review.py VIDEO RUN_DIR OUT_DIR --turn 2116 --kick 2152

RUN_DIR is a `kinetica_preview --pose native --player-model` output. Both rows
come from the same frames.jsonl: the native 77-joint SOMA skeleton and the C2
22-joint target skeleton. Each has marks across the limbs that turn with the
bone's twist. The views are fixed: camera side, far side, left side and
above, at one scale and with the same light. The source crop and the C2
skinned character (the preview's 03 panel) are shown alongside. Writes:
native_speed.mp4, quarter_speed.mp4, one paused turntable per event frame and
worst_frames.png for any frames passed with --worst. Needs NumPy and OpenCV.
Outputs show private footage: keep them out of Git.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_native import KINETICA, SOMA_OF, matrices  # noqa: E402
from rig import native  # noqa: E402

W, H = 1920, 1080
INK, PANEL, LIGHT, MUTED = (26, 19, 13), (40, 31, 23), (244, 245, 234), (188, 169, 152)
MINT, SKY, AMBER = (193, 236, 81), (248, 186, 93), (81, 198, 255)
KINETICA_PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
MARKED = ["LeftArm", "LeftForeArm", "RightArm", "RightForeArm", "LeftLeg", "RightLeg", "LeftFoot",
          "RightFoot", "Head"]
CHILD = {"LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand", "RightArm": "RightForeArm",
         "RightForeArm": "RightHand", "LeftLeg": "LeftFoot", "RightLeg": "RightFoot",
         "LeftFoot": "LeftToeBase", "RightFoot": "RightToeBase", "Head": "Neck"}
VIEWS = [("CAMERA SIDE", 180.0, 0.0), ("FAR SIDE", 0.0, 0.0), ("LEFT SIDE", -90.0, 0.0), ("ABOVE", 180.0, 89.9)]


def view_axes(azimuth_deg, elevation_deg):
    """Screen right and up for an orthographic camera looking along azimuth (x ahead, y left, z up)."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    look = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), -np.sin(e)])
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    return right, up


def mark_axes(rotations, positions, joints, children):
    """For each marked bone, a rest axis across the bone, fixed from frame 0."""
    out = []
    for j, c in zip(joints, children):
        bone = positions[0, c] - positions[0, j]
        rest = rotations[0, j].T @ (bone / np.linalg.norm(bone))
        k = int(np.argmin(np.abs(rest)))
        axis = np.eye(3)[k] - rest * rest[k]
        out.append(axis / np.linalg.norm(axis))
    return out


class Skeleton:
    def __init__(self, positions, rotations, parents, marks, colours, radius, hips):
        self.p, self.r, self.parents, self.radius, self.hips = positions, rotations, parents, radius, hips
        self.colours = colours
        joints = [m[0] for m in marks]
        self.marks = list(zip(joints, mark_axes(rotations, positions, joints, [m[1] for m in marks])))

    def draw(self, img, t, right, up, origin, scale):
        p = self.p[t] - [self.p[t, self.hips, 0], self.p[t, self.hips, 1], 0.0]   # hip-centred horizontally
        xy = lambda v: (int(round(origin[0] + scale * v @ right)), int(round(origin[1] - scale * v @ up)))
        for j, parent in enumerate(self.parents):
            if parent >= 0:
                cv2.line(img, xy(p[parent]), xy(p[j]), INK, 5, cv2.LINE_AA)
                cv2.line(img, xy(p[parent]), xy(p[j]), self.colours[j], 3, cv2.LINE_AA)
        for j in range(self.hips, len(self.parents)):
            cv2.circle(img, xy(p[j]), self.radius, LIGHT, -1, cv2.LINE_AA)
        for j, axis in self.marks:
            end = p[j] + 0.11 * (self.r[t, j] @ axis)
            cv2.line(img, xy(p[j]), xy(end), INK, 5, cv2.LINE_AA)
            cv2.line(img, xy(p[j]), xy(end), AMBER, 3, cv2.LINE_AA)


def side_colours(names):
    return [MINT if n.startswith("Left") else SKY if n.startswith("Right") else LIGHT for n in names]


def build(rows):
    public = {n: i + 1 for i, n in enumerate(native.NAMES)}
    n_pos = np.array([r["native"]["upright_m"] for r in rows])
    n_rot = matrices([r["native"]["upright_wxyz"] for r in rows])
    n_parents = [-1] + [p for p in native.PUBLIC_PARENTS[1:]]
    n_parents[1] = -1                                               # leave out the virtual Root
    nat = Skeleton(n_pos, n_rot, n_parents,
                   [(public[SOMA_OF[KINETICA.index(m)]], public[SOMA_OF[KINETICA.index(CHILD[m])]]) for m in MARKED],
                   side_colours(["Root"] + native.NAMES), 2, hips=1)
    c_pos = np.array([r["rig_local_m"] for r in rows])
    c_rot = matrices([r["rig_rotations_wxyz"] for r in rows])
    c2 = Skeleton(c_pos, c_rot, KINETICA_PARENT,
                  [(KINETICA.index(m), KINETICA.index(CHILD[m])) for m in MARKED], side_colours(KINETICA), 4, hips=0)
    return nat, c2


def panel_frame(video_frame, preview_frame, row, nat, c2, t, label, views=VIEWS):
    img = np.full((H, W, 3), INK, np.uint8)
    cv2.putText(img, "KINETICA  C3 review", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, MINT, 2, cv2.LINE_AA)
    cv2.putText(img, f"FRAME {row['frame']}   {label}", (430, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, LIGHT, 2,
                cv2.LINE_AA)
    # Source crop around the followed box.
    x0, y0, x1, y1 = row["box_px"]
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.62
    crop = video_frame[max(0, int(cy - half)):int(cy + half), max(0, int(cx - half)):int(cx + half)]
    img[70:530, 24:484] = cv2.resize(crop, (460, 460))
    cv2.putText(img, "SOURCE", (24, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.55, LIGHT, 1, cv2.LINE_AA)
    img[590:1050, 24:336] = preview_frame[128:588, 1584:1896]
    cv2.putText(img, "C2 SKINNED", (346, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.55, LIGHT, 1, cv2.LINE_AA)
    cv2.putText(img, "(rotations from", (346, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "positions; C4 will", (346, 662), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "skin native)", (346, 684), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    pw, ph = 350, 480
    for r, (name, skel) in enumerate((("NATIVE SOMA-77", nat), ("C2 TARGET 22", c2))):
        for c, (title, az, el) in enumerate(views):
            x, y = 520 + c * (pw + 8), 70 + r * (ph + 20)
            sub = img[y:y + ph, x:x + pw]
            sub[:] = PANEL
            right, up = view_axes(az, el)
            origin = (pw / 2, ph / 2 + 20) if el > 45 else (pw / 2, ph - 50)
            skel.draw(sub, t, right, up, origin, 190 if el < 45 else 150)
            cv2.putText(sub, f"{name}  {title}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LIGHT, 1, cv2.LINE_AA)
    cv2.putText(img, "Amber marks turn with each bone's twist. Fixed views, one scale. Body only: hip-centred, "
                "no pitch position.", (520, 1066), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
    return img


def read_frames(path, count):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < count:
        ok, f = cap.read()
        if not ok:
            raise ValueError(f"{path} ended early")
        frames.append(f)
    return frames


def encode(frames, path, fps):
    raw = path.with_suffix(".raw.mp4")
    out = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        out.write(f)
    out.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-crf", "22",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    raw.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--turn", type=int, required=True)
    parser.add_argument("--kick", type=int, required=True)
    parser.add_argument("--worst", type=int, nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.out.exists():
        raise ValueError(f"{args.out} exists; choose a new folder")
    rows = [json.loads(line) for line in (args.run / "frames.jsonl").read_text().splitlines() if line.strip()]
    ids = [r["frame"] for r in rows]
    nat, c2 = build(rows)
    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ids[0])
    if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - ids[0]) > 0.5:
        raise ValueError("Decoder did not reach the first frame")
    source = []
    for _ in ids:
        ok, f = cap.read()
        if not ok:
            raise ValueError("Video ended early")
        source.append(f)
    preview = read_frames(args.run / "preview.mp4", len(ids))
    fps = 25.0
    frames = [panel_frame(source[t], preview[t], rows[t], nat, c2, t, "native speed") for t in range(len(ids))]
    args.out.mkdir(parents=True)
    encode(frames, args.out / "native_speed.mp4", fps)
    quarter = []
    for t in range(len(ids)):
        f = panel_frame(source[t], preview[t], rows[t], nat, c2, t, "quarter speed")
        quarter += [f] * 4
    encode(quarter, args.out / "quarter_speed.mp4", fps)
    for name, frame in (("turn", args.turn), ("kick", args.kick)):
        if frame not in ids:
            raise ValueError(f"--{name} {frame} is outside {ids[0]}-{ids[-1]}")
        t = ids.index(frame)
        spin = []
        for k in range(120):
            az = 180.0 + 3.0 * k
            views = [("TURNING", az, 0.0), ("TURNING +90", az + 90, 0.0), ("TURNING HIGH", az, 35.0),
                     ("ABOVE", 180.0, 89.9)]
            spin.append(panel_frame(source[t], preview[t], rows[t], nat, c2, t,
                                    f"paused {name}, view turning", views))
        encode(spin, args.out / f"turntable_{name}.mp4", fps)
    if args.worst:
        stills = [cv2.resize(panel_frame(source[ids.index(f)], preview[ids.index(f)], rows[ids.index(f)], nat, c2,
                                         ids.index(f), "worst twist difference"), (960, 540))
                  for f in args.worst]
        while len(stills) % 2:
            stills.append(np.full_like(stills[0], 0))
        sheet = np.vstack([np.hstack(stills[i:i + 2]) for i in range(0, len(stills), 2)])
        cv2.imwrite(str(args.out / "worst_frames.png"), sheet)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as why:
        print(f"render_native_review refused: {why}", file=sys.stderr)
        sys.exit(1)
