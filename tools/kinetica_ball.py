#!/usr/bin/env python3
"""Find the player's ball (and any training cones) in a shot and place them next to the GEM-X body.

    python tools/kinetica_ball.py VIDEO MOTION_JSON BALL_JSON [--model models/yolox_s_coco.onnx]

VIDEO is the clip GEM-X read and MOTION_JSON its body-only motion file (one
shot). For every frame of the motion file this finds candidate balls with
the registered YOLOX COCO detector ("sports ball", class 32; MODELS.md),
once on the whole frame and once on a magnified crop around the player,
then picks one ball per frame (or none) by a best-path search that prefers
the ball near the player's feet and smooth movement, so other balls lying
on the pitch are ignored; a run of positions that never comes within a
metre of the player is dropped as someone else's ball.

Each chosen ball is placed in 3D in the motion file's upright frame (hips
above the origin, floor at z = 0) through GEM-X's own camera for that frame:
by default on the ground, where its line of sight meets a ball resting on
the floor. Only when that floor point is much further away than the ball's
size in the picture says (a ball 22 cm across) is it in the air, and then
placed by its size. A ball in the air always looks that way (its line of
sight passes over the spot below it); a small ball's size is too uncertain
(and the lens only assumed) to move a ball off the ground otherwise.
Gaps of up to MAX_BRIDGE frames between two seen positions are filled in a
straight line and marked "bridged"; anything longer stays "missing".
Nothing is invented: a frame with no ball says so.

Training cones are found by shape and colour (white, wider than tall,
narrower at the top, on grass) every third frame and followed through the
shot (the camera may pan); one seen in fewer than five of those frames, or
more than CONE_MAX_M from the player, is dropped. Each is placed on the
floor below its base, every frame (a running median over 5 frames takes
out the camera estimate's shake),
and anything the detector calls a ball while sitting on a cone is dropped,
so the ball and the cones are never confused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BALL_CLASS = 32               # COCO "sports ball"
BALL_DIAMETER_M = 0.22        # FIFA size 5: 68-70 cm round
MIN_SCORE = 0.25
MAX_BRIDGE = 6
AIR_RATIO = 1.8               # the floor point this much further away than the size says: in the air
SCHEMA = "kinetica.ball/1"


# ---------------------------------------------------------------- detection

def yolox_grid(size=640, strides=(8, 16, 32)):
    cells = []
    for s in strides:
        g = size // s
        yy, xx = np.mgrid[0:g, 0:g]
        cells.append(np.stack([xx.ravel(), yy.ravel(), np.full(g * g, s)], 1))
    return np.concatenate(cells).astype(np.float64)


def decode_balls(out, scale, grid, min_score=MIN_SCORE):
    """YOLOX rows [cx, cy, log w, log h, obj, classes...] -> [(score, cx, cy, w, h)] in input pixels / scale."""
    score = out[:, 4] * out[:, 5 + BALL_CLASS]
    keep = np.where(score >= min_score)[0]
    res = []
    for i in keep:
        s = grid[i, 2]
        res.append((float(score[i]), (out[i, 0] + grid[i, 0]) * s / scale, (out[i, 1] + grid[i, 1]) * s / scale,
                    float(np.exp(out[i, 2]) * s / scale), float(np.exp(out[i, 3]) * s / scale)))
    return res


def nms(dets, iou=0.4):
    """Greedy suppression of overlapping (score, cx, cy, w, h) boxes, best first."""
    dets = sorted(dets, reverse=True)
    kept = []
    for d in dets:
        ok = True
        for k in kept:
            ax0, ay0, ax1, ay1 = d[1] - d[3] / 2, d[2] - d[4] / 2, d[1] + d[3] / 2, d[2] + d[4] / 2
            bx0, by0, bx1, by1 = k[1] - k[3] / 2, k[2] - k[4] / 2, k[1] + k[3] / 2, k[2] + k[4] / 2
            inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
            union = d[3] * d[4] + k[3] * k[4] - inter
            if union > 0 and inter / union > iou:
                ok = False
                break
        if ok:
            kept.append(d)
    return kept


class Detector:
    def __init__(self, model):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.grid = yolox_grid()

    def run(self, img):
        import cv2
        h, w = img.shape[:2]
        r = min(640 / w, 640 / h)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        pad = np.full((640, 640, 3), 114, np.uint8)
        pad[:nh, :nw] = cv2.resize(img, (nw, nh))
        # The registered YOLOX export takes BGR pixels 0-255, padded with 114.
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        return decode_balls(self.sess.run(None, {self.name: blob})[0][0], r, self.grid)

    def frame(self, img, box):
        """Balls on the whole frame and on a magnified crop around the player box."""
        found = list(self.run(img))
        if box is not None:
            x0, y0, x1, y1 = box
            bh = y1 - y0
            cx = (x0 + x1) / 2
            H, W = img.shape[:2]
            cx0, cy0 = int(max(0, cx - 1.1 * bh)), int(max(0, y0 - 0.2 * bh))
            cx1, cy1 = int(min(W, cx + 1.1 * bh)), int(min(H, y1 + 0.7 * bh))
            if cx1 - cx0 > 16 and cy1 - cy0 > 16:
                found += [(s, x + cx0, y + cy0, w, h) for s, x, y, w, h in self.run(img[cy0:cy1, cx0:cx1])]
        return nms(found)


# ----------------------------------------------------------------- tracking

def choose_path(candidates, away, heights, missing_cost=2.5, near=0.6, step=3.0, max_step=0.75):
    """One ball (index into candidates[t]) or None per frame, by dynamic programming.

    candidates[t]: [(score, cx, cy, w, h)]; away[t][j]: how far candidate j
    lies from the player's hips along the floor, in metres (so a ball high in
    the picture but metres behind the player is far, as it is);
    heights[t]: the player's box height in pixels, the unit for movement in
    the picture. Cost: -log(score) + near * metres beyond half a metre from
    the hips for a chosen ball, missing_cost for none, and step * movement
    (beyond 5 % of a body height) between two chosen balls in adjacent
    frames; moving more than max_step body heights in one frame is not
    allowed. A ball lying 5 m away therefore costs more than none at all.
    """
    n = len(candidates)
    if n == 0:
        return []
    states = [list(range(len(c))) + [None] for c in candidates]

    def unary(t, j):
        if j is None:
            return missing_cost
        return -np.log(max(candidates[t][j][0], 1e-6)) + near * max(0.0, away[t][j] - 0.5)

    def pair(t, i, j):
        if i is None or j is None:
            return 0.0
        a, b = candidates[t - 1][i], candidates[t][j]
        d = np.hypot(b[1] - a[1], b[2] - a[2]) / heights[t]
        return np.inf if d > max_step else step * max(0.0, d - 0.05)

    cost = [unary(0, j) for j in states[0]]
    back = []
    for t in range(1, n):
        nc, nb = [], []
        for j in states[t]:
            best, arg = np.inf, 0
            for k, i in enumerate(states[t - 1]):
                c = cost[k] + pair(t, i, j)
                if c < best:
                    best, arg = c, k
            nc.append(best + unary(t, j))
            nb.append(arg)
        cost, back = nc, back + [nb]
    k = int(np.argmin(cost))
    path = [states[-1][k]]
    for t in range(n - 1, 0, -1):
        k = back[t - 1][k]
        path.append(states[t - 1][k])
    return path[::-1]


def keep_owned(path, candidates, away, heights, owned_m=1.0, link=0.3):
    """Drop stretches of the path that never come near the player.

    A stretch is a run of chosen balls in adjacent frames, each within
    `link` body heights of the last in the picture. It is the player's ball
    only if at least once it is within owned_m metres of the hips; a ball
    lying elsewhere on the pitch that the player never reaches is not.
    """
    path = list(path)
    t = 0
    while t < len(path):
        if path[t] is None:
            t += 1
            continue
        run = [t]
        while run[-1] + 1 < len(path) and path[run[-1] + 1] is not None:
            a = candidates[run[-1]][path[run[-1]]]
            b = candidates[run[-1] + 1][path[run[-1] + 1]]
            if np.hypot(b[1] - a[1], b[2] - a[2]) / heights[run[-1] + 1] > link:
                break
            run.append(run[-1] + 1)
        if min(away[i][path[i]] for i in run) > owned_m:
            for i in run:
                path[i] = None
        t = run[-1] + 1
    return path


# -------------------------------------------------------------------- cones

CONE_MIN_SAMPLES = 5      # a cone is seen in at least this many samples (every 3rd frame: half a second)
CONE_MAX_M = 6.0          # cones further than this from the player are left out


def find_cones(img, exclude=()):
    """White training cones in one picture: [(cx, bottom, width, height, (b, g, r))].

    A cone is a white patch (bright, unsaturated) wider than it is tall,
    narrower at the top than at the bottom (a dome or saucer), filling
    roughly a triangle of its box, with grass (green) just below it. Line
    markings (long and thin), socks and text fail those tests; anything
    overlapping a box in `exclude` (the player, the ball) is skipped.
    """
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] >= 175) & (hsv[..., 1] <= 50)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    H, W = white.shape
    out = []
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if not (10 <= w <= 120 and 6 <= h <= 70 and 1.2 <= w / h <= 3.5):
            continue
        fill = area / float(w * h)
        if not 0.3 <= fill <= 0.8:
            continue
        mask = labels[y:y + h, x:x + w] == k
        third = max(1, h // 3)
        top, bottom = mask[:third].sum(1).max(), mask[-third:].sum(1).max()
        if not top <= 0.7 * bottom:
            continue
        if any(x < bx1 and x + w > bx0 and y < by1 and y + h > by0 for bx0, by0, bx1, by1 in exclude):
            continue
        y0, y1 = min(H, y + h + 2), min(H, y + h + 8)
        if y1 <= y0:
            continue
        below = hsv[y0:y1, max(0, x):min(W, x + w)]
        if not (np.median(below[..., 0]) >= 30 and np.median(below[..., 0]) <= 90 and np.median(below[..., 1]) >= 40):
            continue
        colour = img[y:y + h, x:x + w][mask].mean(0)
        out.append((x + w / 2.0, float(y + h), float(w), float(h), tuple(float(c) for c in colour)))
    return out


def track_cones(per_frame, max_step=30.0, first_step=45.0, min_samples=CONE_MIN_SAMPLES):
    """Follow cones through sampled frames while the camera pans.

    per_frame: find_cones results for each sampled frame, in order. A track
    predicts its next position from its own last movement (a pan moves every
    cone the same way); each detection joins the track whose prediction is
    nearest, within max_step pixels (first_step before a track has moved).
    Tracks seen in fewer than min_samples samples are dropped (a sock, a
    glint, a boot). Returns tracks as {sample index: (cx, bottom, width,
    height, colour)}.
    """
    def predict(tr, k):
        keys = sorted(tr)
        last = np.array(tr[keys[-1]][:2])
        if len(keys) < 2:
            return last, first_step
        prev = np.array(tr[keys[-2]][:2])
        velocity = (last - prev) / (keys[-1] - keys[-2])
        return last + velocity * (k - keys[-1]), max_step

    tracks = []
    for k, found in enumerate(per_frame):
        free = list(found)
        pairs = []
        for t, tr in enumerate(tracks):
            if max(tr) < k - 3:
                continue
            guess, reach = predict(tr, k)
            for j, c in enumerate(free):
                d = float(np.hypot(c[0] - guess[0], c[1] - guess[1]))
                if d <= reach:
                    pairs.append((d, t, j))
        used_t, used_j = set(), set()
        for d, t, j in sorted(pairs):   # closest pairs first, each used once
            if t in used_t or j in used_j:
                continue
            tracks[t][k] = free[j]
            used_t.add(t)
            used_j.add(j)
        tracks += [{k: c} for j, c in enumerate(free) if j not in used_j]
    return [tr for tr in tracks if len(tr) >= min_samples]


def cone_at(track, k):
    """A cone's (cx, bottom, width, height) at sample position k (may be fractional), or None outside its track."""
    keys = sorted(track)
    if k < keys[0] - 1 or k > keys[-1] + 1:
        return None
    lo = max([q for q in keys if q <= k], default=keys[0])
    hi = min([q for q in keys if q >= k], default=keys[-1])
    a, b = np.array(track[lo][:4]), np.array(track[hi][:4])
    u = 0.0 if hi == lo else (k - lo) / (hi - lo)
    return a * (1 - u) + b * u


def floor_point(cx, cy, focal, principal, rotation, offset, height=0.0):
    """Where the line of sight through a pixel meets z = height in the upright frame, or None."""
    R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    t = np.asarray(offset, dtype=np.float64)
    d = R @ np.array([(cx - principal[0]) / focal, (cy - principal[1]) / focal, 1.0])
    if abs(d[2]) < 1e-9:
        return None, None
    depth = (height - t[2]) / d[2]
    if depth <= 0:
        return None, None
    return t + d * depth, depth


# ---------------------------------------------------------------- placement

def place(cx, cy, diameter_px, focal, principal, rotation, offset, radius=BALL_DIAMETER_M / 2):
    """3D ball centre in the upright frame (floor z = 0) and how it was placed.

    rotation, offset: upright = rotation @ camera + offset. A ball on the
    floor has its centre at z = radius on the line of sight; that is where it
    goes unless the line never reaches the floor in front of the camera or
    reaches it more than AIR_RATIO times further away than the ball's size
    says, when it is in the air and placed by its size.
    """
    ray = np.array([(cx - principal[0]) / focal, (cy - principal[1]) / focal, 1.0])
    R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    t = np.asarray(offset, dtype=np.float64)
    size_depth = focal * 2 * radius / max(diameter_px, 1e-6)
    by_size = R @ (ray * size_depth) + t
    d = R @ ray
    origin = t   # the camera, in the upright frame
    if abs(d[2]) > 1e-9:
        ground_depth = (radius - origin[2]) / d[2]
        if ground_depth > 0:
            if ground_depth <= AIR_RATIO * size_depth:
                return origin + d * ground_depth, "ground"
    p = by_size.copy()
    p[2] = max(p[2], radius)
    return p, "size"


def bridge(points, max_gap=MAX_BRIDGE):
    """Fill gaps of at most max_gap frames between two known points linearly."""
    out = [None if p is None else np.asarray(p, dtype=np.float64) for p in points]
    states = ["seen" if p is not None else "missing" for p in points]
    known = [i for i, p in enumerate(out) if p is not None]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap + 1:
            for i in range(a + 1, b):
                u = (i - a) / (b - a)
                out[i] = out[a] * (1 - u) + out[b] * u
                states[i] = "bridged"
    return out, states


def running_median(points, half=2):
    """Each point replaced by the median of itself and up to `half` neighbours
    either side (gaps skipped). The camera estimate shakes from frame to frame,
    and a cone does not move, so its jitter is noise."""
    out = []
    for i, p in enumerate(points):
        if p is None:
            out.append(None)
            continue
        near = [q for q in points[max(0, i - half):i + half + 1] if q is not None]
        out.append([float(v) for v in np.median(np.array(near), 0)])
    return out


# --------------------------------------------------------------------- main

def main(argv=None):
    import cv2
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("motion", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--model", type=Path, default=Path("models/yolox_s_coco.onnx"))
    a = ap.parse_args(argv)
    if not a.model.exists():
        sys.exit(f"Ball detector missing: {a.model}. Run the model download script (see MODELS.md).")
    motion = json.loads(a.motion.read_text())
    if not motion.get("body_only"):
        sys.exit("kinetica_ball.py needs a body-only motion file (pitch clips are not supported yet)")
    frames = motion["frames"]
    for f in frames:
        if "upright_from_camera" not in f:
            sys.exit(f"Frame {f['frame']} has no upright_from_camera: re-run GEM-X with this version")
    det = Detector(a.model)
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.video}")
    want = {f["frame"]: i for i, f in enumerate(frames)}
    cands, heights, cone_sets = [None] * len(frames), [None] * len(frames), []
    index = 0
    while want:
        ok, img = cap.read()
        if not ok:
            break
        if index in want:
            i = want.pop(index)
            box = frames[i]["box_px"]
            balls = det.frame(img, box)
            heights[i] = max(box[3] - box[1], 1.0)
            if i % 3 == 0:
                # Cones by the player's feet overlap the player's box, so only
                # the balls are excluded here; a white boot moves too much to
                # survive track_cones.
                cone_sets.append(find_cones(img, [(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
                                                  for _, x, y, w, h in balls]))
            cands[i] = balls
        index += 1
    if want:
        sys.exit(f"The video ended before frames {sorted(want)[:5]}")
    tracks = track_cones(cone_sets)
    # A "ball" sitting on a cone is the cone.
    for i in range(len(frames)):
        here = [c for c in (cone_at(tr, i / 3) for tr in tracks) if c is not None]
        cands[i] = [c for c in cands[i] if not any(abs(c[1] - k[0]) < k[2] / 2 and k[1] - k[3] <= c[2] <= k[1] + 2
                                                   for k in here)]
    away = []
    for i, f in enumerate(frames):
        cam, up = f["camera"], f["upright_from_camera"]
        row = []
        for s_, x, y, w, h in cands[i]:
            p, _ = place(x, y, (w + h) / 2, cam["focal_px"], cam["principal_px"], up["rotation"], up["offset_m"])
            row.append(float(np.hypot(p[0], p[1])))
        away.append(row)
    path = keep_owned(choose_path(cands, away, heights), cands, away, heights)
    points, methods = [], []
    for i, f in enumerate(frames):
        j = path[i]
        if j is None:
            points.append(None)
            methods.append(None)
            continue
        s, x, y, w, h = cands[i][j]
        cam = f["camera"]
        p, how = place(x, y, (w + h) / 2, cam["focal_px"], cam["principal_px"],
                       f["upright_from_camera"]["rotation"], f["upright_from_camera"]["offset_m"])
        points.append(p)
        methods.append(how)
    filled, states = bridge(points)
    out = {"schema": SCHEMA, "video": str(a.video.name), "motion": str(a.motion.name),
           "detector": a.model.name, "class": "sports ball (COCO 32)", "radius_m": BALL_DIAMETER_M / 2,
           "frame_axes": "motion file upright frame: hips above the origin, floor z = 0", "frames": []}
    out["cones"] = []
    for tr in tracks:
        per, radii, px = [], [], []
        for i, f in enumerate(frames):
            c = cone_at(tr, i / 3)
            px.append(None if c is None else [float(v) for v in c[:4]])
            if c is None:
                per.append(None)
                continue
            cam, up = f["camera"], f["upright_from_camera"]
            base, depth = floor_point(c[0], c[1], cam["focal_px"], cam["principal_px"], up["rotation"], up["offset_m"])
            per.append(None if base is None else [float(v) for v in base])
            if depth is not None:
                radii.append(0.5 * c[2] * depth / cam["focal_px"])
        if not radii:
            continue
        per = running_median(per)
        far = [np.hypot(p[0], p[1]) for p in per if p is not None]
        if not far or np.median(far) > CONE_MAX_M:
            continue   # the far side of the field: no use beside this player
        radius = float(np.clip(np.median(radii), 0.06, 0.2))
        colour = np.median(np.array([c[4] for c in tr.values()]), 0)
        first = tr[min(tr)]
        out["cones"].append({"px_first": [float(v) for v in first[:4]], "seen_share": len(tr) / max(len(cone_sets), 1),
                             "colour_rgb": [float(colour[2]) / 255, float(colour[1]) / 255, float(colour[0]) / 255],
                             "radius_m": radius, "height_m": float(np.clip(0.8 * radius, 0.04, 0.12)),
                             "px": px, "base_upright_m": per})
    for i, f in enumerate(frames):
        j = path[i]
        row = {"frame": f["frame"], "state": states[i], "candidates": len(cands[i])}
        if j is not None:
            s, x, y, w, h = cands[i][j]
            row.update(px=[x, y, (w + h) / 2], score=s, method=methods[i])
        if filled[i] is not None:
            row["upright_m"] = [float(v) for v in filled[i]]
        out["frames"].append(row)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
    seen = sum(s == "seen" for s in states)
    print(f"wrote {a.output}: {len(frames)} frames, ball seen on {seen}, bridged on {states.count('bridged')}, "
          f"missing on {states.count('missing')}; on the ground {methods.count('ground')}, in the air {methods.count('size')}; "
          f"{len(out['cones'])} cones")


if __name__ == "__main__":
    main()
