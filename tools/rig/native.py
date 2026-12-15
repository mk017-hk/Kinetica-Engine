"""SOMA-77 public skeleton, omitting the asset's extra Root above Hips."""

import numpy as np


def _skeleton():
    names, parents = [], []

    def chain(parent, *joints):
        for name in joints:
            names.append(name)
            parents.append(parent)
            parent = len(names) - 1
        return parent

    chain(-1, "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd")
    for name in ("Jaw", "LeftEye", "RightEye"):
        chain(6, name)
    for side in ("Left", "Right"):
        hand = chain(3, *(side + n for n in ("Shoulder", "Arm", "ForeArm", "Hand")))
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            segments = "123" if finger == "Thumb" else "1234"
            chain(hand, *(side + "Hand" + finger + n for n in [*segments, "End"]))
    for side in ("Left", "Right"):
        chain(0, *(side + n for n in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")))
    return names, parents


NAMES, PARENTS = _skeleton()


def validate_layout(m):
    if m["joint_names"] != NAMES or m.get("joint_parents", PARENTS) != PARENTS:
        raise ValueError("Wrong SOMA joint order or parents")
    frames = m["frames"]
    if not frames or any(type(f["frame"]) is not int or f["frame"] != frames[0]["frame"] + i
                         for i, f in enumerate(frames)):
        raise ValueError("Need consecutive source frames")
    if any("pts_ms" in f for f in frames):
        pts = np.array([f.get("pts_ms", np.nan) for f in frames], dtype=float)
        if not np.isfinite(pts).all() or not np.allclose(np.diff(pts), 1000 / m["video"]["fps"], atol=1.0):
            raise ValueError("Timestamp gap or variable frame rate in constant-rate playback")


def prediction_channels(params, keypoints, timestamps):
    """Retain the original GEM-X camera parameters, never infer bone twist from XYZ."""
    count = len(timestamps)
    pts = np.asarray(timestamps, dtype=float)
    if not count or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError("Invalid decoder timestamps")
    if keypoints.shape != (count, 77, 3) or not np.isfinite(keypoints).all():
        raise ValueError("Invalid native 2D observations")
    arrays = {}
    for key, width in (("global_orient", 3), ("body_pose", 228), ("transl", 3),
                       ("identity_coeffs", 128), ("scale_params", 57)):
        a = np.asarray(params[key])
        if key in ("identity_coeffs", "scale_params") and a.shape == (1, width):
            a = np.broadcast_to(a[:, None], (1, count, width))
        if a.shape != (1, count, width) or not np.isfinite(a).all():
            raise ValueError(f"Invalid native SOMA parameter {key}: {a.shape}")
        arrays[key] = a[0]
    for i in range(count):
        yield {
            "pts_ms": float(pts[i]),
            "observations_px_score": keypoints[i].tolist(),
            "soma_incam": {name: values[i].tolist() for name, values in arrays.items()},
        }
