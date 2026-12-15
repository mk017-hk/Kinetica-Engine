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
    if not np.isfinite(m["video"]["fps"]) or m["video"]["fps"] <= 0:
        raise ValueError("Invalid frame rate")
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


def read_record(record):
    """Check pitch coordinates against the saved camera rays before using scale."""
    if record["schema"] != "kinetica.motion_record/1":
        raise ValueError("Expected kinetica.motion_record/1")
    source = record["source"]
    validate_layout(source)
    if (record["camera_axes"] != ["right", "down", "away"]
            or record["pitch_axes"] != ["length", "width", "up"]):
        raise ValueError("Unexpected axes")
    scale = record["body_scale"]
    if not np.isfinite(scale) or scale <= 0 or not np.isclose(
        record["standing_height_m"], source["rest_standing_height_m"] * scale
    ):
        raise ValueError("Inconsistent body scale")
    count = 0
    for row, f in zip(record["frames"], source["frames"], strict=True):
        cam = f["camera"]
        placed = row["placement"]
        expected = "calibrated" if cam["calibrated"] else "interpolated"
        if (row["frame"] != f["frame"] or row["pts_ms"] != f.get("pts_ms")
                or row["camera_source"] != expected or (placed is not None) != cam["calibrated"]):
            raise ValueError(f"Inconsistent frame, time or camera at {f['frame']}")
        q = np.asarray(f["joints_cam_m"], dtype=float)
        if q.shape != (77, 3) or not np.isfinite(q).all() or np.any(q[:, 2] <= 0):
            raise ValueError("Invalid camera joints")
        R = np.asarray(cam["world_to_camera"]).reshape(3, 3)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
            raise ValueError("Camera must be a proper rotation")
        if placed is None:
            continue
        count += 1
        pitch = np.asarray(placed["joints_pitch_m"])
        shifted = scale * (q + q[0] * (placed["depth_correction"] - 1))
        expected_xyz = shifted @ R + cam["xyz_m"]
        if pitch.shape != (77, 3) or not np.allclose(pitch, expected_xyz, atol=1e-5, rtol=0):
            raise ValueError(f"Incorrect pitch transform at {f['frame']}")
        projected = (pitch - cam["xyz_m"]) @ R.T
        difference = projected[:, :2] / projected[:, 2:] - q[:, :2] / q[:, 2:]
        shift = np.linalg.norm(difference, axis=1) * cam["focal_px"]
        saved = np.asarray(placed["shift_from_model_px"])
        if saved.shape != (77,) or not np.allclose(saved, shift, atol=0.0002, rtol=0):
            raise ValueError(f"Incorrect image displacement at {f['frame']}")
    if not count:
        raise ValueError("No pitch placements")
    return source, scale
