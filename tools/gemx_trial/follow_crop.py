"""Cut a square video that follows one player, for GEM-X.

Detects people with the project's licensed YOLOX-s COCO model in a window
around the player's last known position and keeps the nearest box, walking
forwards and backwards from one known seed position. The crop centre is
smoothed so the window glides instead of jumping.

Usage: follow_crop.py VIDEO MODEL START END SEED_FRAME SEED_X SEED_Y CROP OUT_SIZE OUT.mp4 OUT.json
"""
import json, sys
import cv2, numpy as np, onnxruntime as ort

video, model = sys.argv[1:3]
start, end, seed, sx, sy, crop, outsz = map(int, sys.argv[3:10])
out_mp4, out_json = sys.argv[10:12]
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
SIZE = 640
g, st = [], []
for s in (8, 16, 32):
    n = SIZE // s
    yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    g.append(np.stack((xv, yv), 2).reshape(-1, 2)); st.append(np.full((n * n, 1), s))
GRID, STRIDE = np.concatenate(g).astype(np.float32), np.concatenate(st).astype(np.float32)

def people(img):
    x = img.transpose(2, 0, 1)[None].astype(np.float32)
    o = sess.run(None, {"images": x})[0][0]
    xy = (o[:, :2] + GRID) * STRIDE; wh = np.exp(o[:, 2:4]) * STRIDE
    b = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    s = o[:, 4] * o[:, 5]
    k = s > 0.35
    b, s = b[k], s[k]
    idx = cv2.dnn.NMSBoxes([[float(a), float(c), float(e - a), float(d - c)] for a, c, e, d in b], s.tolist(), 0.35, 0.45)
    return [b[i] for i in np.array(idx).flatten()] if len(idx) else []

cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
frames = []
for f in range(start, end + 1):
    ok, img = cap.read()
    if not ok: break
    frames.append(img)
H, W = frames[0].shape[:2]

def find(img, c):
    x0 = int(np.clip(c[0] - SIZE / 2, 0, W - SIZE)); y0 = int(np.clip(c[1] - SIZE / 2, 0, H - SIZE))
    best = None
    for b in people(img[y0:y0 + SIZE, x0:x0 + SIZE]):
        cc = np.array([(b[0] + b[2]) / 2 + x0, (b[1] + b[3]) / 2 + y0])
        d = np.linalg.norm(cc - c)
        if d < 70 and (best is None or d < best[0]): best = (d, cc, float(b[3] - b[1]))
    return best

centres = {}
for direction in (1, -1):
    c = np.array([sx, sy], float)
    f = seed
    while start <= f <= start + len(frames) - 1:
        hit = find(frames[f - start], c)
        if hit is None:
            print("lost at", f); break
        c = hit[1]; centres[f] = (c.tolist(), hit[2]); f += direction
fs = sorted(centres)
print("tracked", fs[0], "to", fs[-1], len(fs), "frames")
xy = np.array([centres[f][0] for f in fs])
k = 7
pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode="edge")
smooth = np.array([pad[i:i + k].mean(0) for i in range(len(xy))])
w = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25, (outsz, outsz))
meta = []
for f, c in zip(fs, smooth):
    x0 = int(round(np.clip(c[0] - crop / 2, 0, W - crop))); y0 = int(round(np.clip(c[1] - crop / 2, 0, H - crop)))
    w.write(cv2.resize(frames[f - start][y0:y0 + crop, x0:x0 + crop], (outsz, outsz), interpolation=cv2.INTER_CUBIC))
    meta.append({"frame": f, "x0": x0, "y0": y0, "crop": crop, "out": outsz, "box_h": centres[f][1]})
w.release()
json.dump(meta, open(out_json, "w"))
