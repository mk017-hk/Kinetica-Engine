"""Train a small offline 2D gap repair model from reviewed MoveNet tracks.

Fit a regularised linear combination of trajectory corrections in PyTorch.
Only use this for a missing limb joint with a visible parent and context on
both sides. One example hides five frames of that joint. Scores measure
agreement with the detector on visible joints, not anatomical accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# MoveNet indices after dropping the five facial points.
JOINTS = {2: 'elbow', 3: 'elbow', 4: 'wrist', 5: 'wrist',
          8: 'knee', 9: 'knee', 10: 'ankle', 11: 'ankle'}
FEATURES = ('target_tangents', 'parent_departure', 'parent_tangents')
GAP = 5
MIN_SCORE = .5


def inputs(window, j):
    """For an 11-frame window, predict frames 3..7 using 0,2,8,10 and the parent."""
    if j not in JOINTS or window.shape != (11, 12, 3):
        raise ValueError('Expected 11 MoveNet limb frames and a supported joint')
    u = np.arange(1, GAP+1, dtype=float)[:, None] / (GAP+1)

    def context(index):
        seen = window[[0, 2, 8, 10], index]
        if not np.isfinite(seen).all() or np.min(seen[:, 2]) < MIN_SCORE:
            return None
        prev, a, b, nxt = seen[:, :2]
        linear = a + u * (b - a)
        # Cubic Hermite deviation from the chord using two-frame velocities.
        start = (a - prev) * 3 - (b - a)
        end = (nxt - b) * 3 - (b - a)
        deviation = u * (1-u) * ((1-u) * start - u * end)
        return linear, deviation

    child, parent = context(j), context(j-2)
    visible = window[3:8, j-2]
    if child is None or parent is None or not np.isfinite(visible).all() or np.min(visible[:, 2]) < MIN_SCORE:
        return None
    x = np.stack([child[1], visible[:, :2] - parent[0], parent[1]], axis=-1)
    return child[0], x


def predict(window, j, weights):
    """Return five (x, y) estimates, or None if the visible context is unreliable."""
    sample = inputs(window, j)
    if sample is None:
        return None
    if np.shape(weights) != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError('Invalid joint gap weights')
    base, x = sample
    return base + x @ weights


def load_windows(spec, folder):
    groups = {'train': [], 'holdout': []}
    seen = {}
    for split, name, start, stop in spec:
        if split not in groups or Path(name).name != name:
            raise ValueError('Bad split or window name')
        with np.load(folder / name, allow_pickle=False) as data:
            source = str(data['sha256'].item())
            first = int(data['first'].item())
            joints = data['joints'].astype(float)
        if len(source) != 64 or joints.shape[1:] != (12, 3) or not first <= start <= stop < first + len(joints):
            raise ValueError('Bad source, shape or frame range')
        if not np.isfinite(joints).all() or np.any((joints[..., 2] < 0) | (joints[..., 2] > 1)):
            raise ValueError('Invalid observation')
        for other, lo, hi in seen.setdefault(source, []):
            if other != split or (start <= hi and stop >= lo):
                raise ValueError('Source split leakage or overlapping selections')
        seen[source].append((split, start, stop))
        groups[split].append((name, joints[start-first:stop-first+1]))
    return groups, seen


def examples(tracks):
    data = []
    for name, track in tracks:
        for start in range(len(track)-10):
            window = track[start:start+11]
            for j, kind in JOINTS.items():
                truth = window[3:8, j].copy()
                if np.min(truth[:, 2]) < MIN_SCORE:
                    continue
                masked = window.copy()
                masked[3:8, j] = np.nan
                sample = inputs(masked, j)
                if sample is not None:
                    base, features = sample
                    data.append((kind, base, features, truth[:, :2]))
    if not data:
        raise ValueError('No usable five-frame gaps in split')
    return data


def fit(data):
    import torch
    # Share coefficients across x/y, sides and limb types. The zero-weight
    # prior is ordinary interpolation. Ridge scales with observed energy.
    x = torch.from_numpy(np.stack([d[2] for d in data])).reshape(-1, len(FEATURES))
    y = torch.from_numpy(np.stack([d[3]-d[1] for d in data])).flatten()
    gram = x.T @ x
    penalty = gram.trace().clamp_min(1e-9) * .01
    return torch.linalg.solve(gram + penalty * torch.eye(len(FEATURES), dtype=x.dtype), x.T @ y)


def evaluate(data, weights):
    def stats(error):
        values = np.linalg.norm(error, axis=-1)
        return dict(mean_px=float(values.mean()), median_px=float(np.median(values)),
                    p95_px=float(np.percentile(values, 95)))

    report = {}
    for kind in ['all', 'elbow', 'wrist', 'knee', 'ankle']:
        rows = [d for d in data if kind == 'all' or d[0] == kind]
        if not rows:
            report[kind] = {'gaps': 0}
            continue
        x = np.stack([d[2] for d in rows])
        y = np.stack([d[3]-d[1] for d in rows])
        report[kind] = dict(gaps=len(rows), linear=stats(y), cubic=stats(x[..., 0] - y),
                            learned=stats(x @ weights - y))
    return report


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('observations', type=Path)
    p.add_argument('selection', type=Path, help='JSON rows of split, npz name, first, last (inclusive)')
    p.add_argument('output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    spec = json.loads(args.selection.read_text())
    groups, sources = load_windows(spec, args.observations)
    train = examples(groups['train'])
    test = examples(groups['holdout'])
    args.output.mkdir(exist_ok=False, parents=True)
    path = args.output / 'joint_gaps.pt'
    print(f'Fitting {len(train)} five-frame windows on CPU', flush=True)
    weights = fit(train)
    torch.save(dict(weights=weights, gap=GAP, features=FEATURES, score=MIN_SCORE), path)
    restored = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.equal(weights, restored['weights']) or not torch.isfinite(weights).all():
        raise ValueError('Checkpoint verification failed')
    result = dict(model='kinetica.joint_gaps/1', units='1080p pixels', gap=GAP, score=MIN_SCORE,
                  sources=sources, selection=spec, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  frames={k: sum(len(t) for _, t in v) for k, v in groups.items()},
                  train=evaluate(train, weights.numpy()), holdout=evaluate(test, restored['weights'].numpy()))
    (args.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['holdout']['all'], indent=2))


if __name__ == '__main__':
    main()
