"""Extract MoveNet limb observations inside privately reviewed player crops.

Each JSON row is [source number, first, last, square size, equally spaced
centre points]. Coordinates refer to a 400 by 225 review image. First/last
are inclusive, zero-based frames in a 1920x1080, 25 fps source. Use a
separate row for each shot. Inspect the contact sheets before training.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_HASH = '3dca9f6e5f8a64dc9935a5be06fd8bf81bf01e696c9c05c6f2a650e0a401b763'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def extract(session, path, first, last, side, points):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 25) > .001:
        raise ValueError(f'Expected 25 fps at {path}')
    frames = np.arange(first, last + 1)
    anchors = np.rint(np.linspace(first, last, len(points)))
    centres = np.stack([np.interp(frames, anchors, x) for x in zip(*points)], axis=1)
    scale = 1920 / 400
    size = int(round(side * scale))
    data, review = [], []
    try:
        # Decode ahead of the selected shot to allow inter-frame references.
        start = max(0, first - 100)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError('Seek failed')
        for frame in range(start, last + 1):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (1080, 1920) or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - frame * 40) > 1:
                raise ValueError(f'Invalid frame or timestamp at {path.name} frame {frame}')
            if frame < first:
                continue
            origin = np.rint(centres[frame - first] * scale - size / 2).astype(int)
            x, y = origin
            crop = cv2.warpAffine(image, np.float32([[1, 0, -x], [0, 1, -y]]), (size, size))
            thumb = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            prediction = session.run(None, {'input': rgb[None].astype(np.int32)})[0][0, 0]
            # Keep shoulders through ankles only. No face features or images in the dataset.
            joints = prediction[5:17, :][:, [1, 0, 2]].copy()
            xy = np.rint(joints[:, :2] * 256).astype(int)
            joints[:, :2] = joints[:, :2] * size + origin
            data.append(joints)
            for i, j in [(0, 1), (6, 7), (0, 6), (1, 7)] + [(i, i+2) for i in (0, 1, 2, 3, 6, 7, 8, 9)]:
                color = (0, 255, 220) if min(joints[i, 2], joints[j, 2]) >= .5 else (100, 60, 255)
                cv2.line(thumb, xy[i], xy[j], color, 2)
            cv2.putText(thumb, str(frame), (4, 22), 0, .65, (255, 255, 255), 2)
            review.append(cv2.resize(thumb, (128, 128)))
    finally:
        cap.release()
    review.extend([np.zeros_like(review[0])] * (-len(review) % 10))
    return np.stack(data), np.vstack([np.hstack(review[i:i+10]) for i in range(0, len(review), 10)])


def main():
    import cv2
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sources', type=Path, help='Private folder containing 01.mp4, 02.mp4 etc.')
    p.add_argument('windows', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model', type=Path, default=Path('models/movenet_thunder.onnx'))
    args = p.parse_args()
    if digest(args.model) != MODEL_HASH:
        raise ValueError('Expected the registered MoveNet Thunder checkpoint')
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), options, providers=['CPUExecutionProvider'])
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for src, first, last, side, points in json.loads(args.windows.read_text()):
        path = args.sources / f'{src:02}.mp4'
        if path not in hashes:
            hashes[path] = digest(path)
        prefix = args.output / f'{src:02}-{first}'
        data, sheet = extract(session, path, first, last, side, points)
        if not cv2.imwrite(str(prefix.with_suffix('.jpg')), sheet):
            raise IOError('Cannot save review sheet')
        np.savez(prefix.with_suffix('.npz'), sha256=hashes[path], first=first, joints=data)
        print(prefix.name, len(data), 'frames', flush=True)


if __name__ == '__main__':
    main()
