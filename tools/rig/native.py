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


# ---------------------------------------------------------------------------
# Decoding GEM-X's native rotations into joint transforms (C3).
#
# SOMA's public skeleton has a virtual Root (index 0 here, parent itself)
# above the 77 joints above. GEM-X's axis-angles are relative to SOMA's
# T-pose joint orientation O (one world rotation per public joint, not the
# identity). The absolute local rotation SOMA's forward kinematics uses is
#     L[j] = O[parent(j)]^T  exp(aa[j])  O[j]
# and each joint's world transform is world[parent] x [L[j] | t[j]], where t
# is the joint's rest offset from its parent for this body's shape. Hips
# takes transl as its offset instead, so the pelvis moves once. Root stays
# at the identity. Metres, radians, column vectors throughout.

PUBLIC_PARENTS = [0] + [p + 1 for p in PARENTS]   # Root first, then the 77


def rotation_matrices(aa):
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3), stable near zero."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1)[..., None, None]
    k = np.zeros(aa.shape[:-1] + (3, 3))
    x, y, z = aa[..., 0], aa[..., 1], aa[..., 2]
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -z, y, -x
    k[..., 1, 0], k[..., 2, 0], k[..., 2, 1] = z, -y, x
    small = theta < 1e-4
    t = np.where(small, 1.0, theta)
    # Series for sin(t)/t and (1-cos t)/t^2 below 1e-4 rad.
    a = np.where(small, 1 - theta**2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - theta**2 / 24, (1 - np.cos(t)) / t**2)
    return np.eye(3) + a * k + b * (k @ k)


def native_local_rotations(global_orient, body_pose, orient):
    """Absolute local rotations (T, 78, 3, 3) from GEM-X's T-pose-relative axis-angles."""
    global_orient = np.asarray(global_orient, dtype=np.float64)
    body_pose = np.asarray(body_pose, dtype=np.float64)
    count = global_orient.shape[0]
    if global_orient.shape != (count, 3) or body_pose.shape != (count, 3 * (len(NAMES) - 1)):
        raise ValueError("Native rotations need 3 + 228 values per frame")
    orient = np.asarray(orient, dtype=np.float64)
    if orient.shape != (len(PUBLIC_PARENTS), 3, 3):
        raise ValueError("Joint orientation needs one 3x3 per public joint, Root included")
    relative = np.concatenate([np.broadcast_to(np.eye(3), (count, 1, 3, 3)),
                               rotation_matrices(global_orient)[:, None],
                               rotation_matrices(body_pose.reshape(count, -1, 3))], axis=1)
    parent_t = np.swapaxes(orient[PUBLIC_PARENTS], -1, -2)
    return parent_t[None] @ relative @ orient[None]


def forward_kinematics(local_rotations, offsets, transl):
    """World transforms (T, 78, 4, 4): world[j] = world[parent] x [L[j] | t[j]]."""
    local_rotations = np.asarray(local_rotations, dtype=np.float64)
    count, joints = local_rotations.shape[:2]
    offsets = np.broadcast_to(np.asarray(offsets, dtype=np.float64), (count, joints, 3)).copy()
    offsets[:, 0] = 0.0
    offsets[:, 1] = np.asarray(transl, dtype=np.float64)
    world = np.zeros((count, joints, 4, 4))
    world[:, 0, :3, :3] = local_rotations[:, 0]
    world[:, 0, 3, 3] = 1.0
    for j in range(1, joints):
        p = PUBLIC_PARENTS[j]
        if not p < j:
            raise ValueError("Parents must precede children")
        world[:, j, :3, :3] = world[:, p, :3, :3] @ local_rotations[:, j]
        world[:, j, :3, 3] = world[:, p, :3, 3] + (world[:, p, :3, :3] @ offsets[:, j, :, None])[..., 0]
        world[:, j, 3, 3] = 1.0
    return world


def rest_offsets(world):
    """Each public joint's offset in its parent's frame, from evaluated transforms."""
    world = np.asarray(world, dtype=np.float64)
    parent = world[:, PUBLIC_PARENTS]
    delta = world[..., :3, 3] - parent[..., :3, 3]
    out = (np.swapaxes(parent[..., :3, :3], -1, -2) @ delta[..., None])[..., 0]
    out[:, 0] = 0.0
    return out


def rotation_angle_deg(a, b):
    """Angle of a^T b for stacks of rotations, degrees, accurate near zero."""
    r = np.swapaxes(a, -1, -2) @ b
    sin = np.linalg.norm(np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                                   r[..., 1, 0] - r[..., 0, 1]], -1), axis=-1) / 2
    cos = (np.trace(r, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arctan2(sin, cos))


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


# ---------------------------------------------------------------------------
# Independent checks of native playback output (C3 review).
#
# One distance rule everywhere: the worst joint's straight-line (Euclidean)
# distance. A joint 0.8 mm off on both x and y is 1.13 mm away and fails a
# 1 mm limit, even though no single coordinate is 1 mm off.

PLAYBACK_LIMIT_MM = 1.0
PLAYBACK_LIMIT_DEG = 0.1


def worst_joint_mm(a, b):
    """Largest per-joint Euclidean distance between two (..., 3) arrays, millimetres."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError(f"Cannot compare joints shaped {a.shape} and {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.inf
    return float(np.linalg.norm(a - b, axis=-1).max(initial=0.0) * 1000)


def matrices_from_wxyz(q):
    """Unit quaternions (..., 4) as {w, x, y, z} to rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def negative_steps(q):
    """Where consecutive quaternions (T, J, 4) point to opposite hemispheres: (frame, joint) pairs."""
    q = np.asarray(q, dtype=np.float64)
    t, j = np.nonzero(np.sum(q[1:] * q[:-1], axis=-1) < 0)
    return list(zip((t + 1).tolist(), j.tolist()))


def fit_rigid(source, target):
    """Proper rotation R and offset c with R source + c ~ target (Kabsch, no mirror)."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    if len(source) < 3 or s[1] < 1e-9:
        raise ValueError("Cannot fit a rigid motion to fewer than three non-collinear joints")
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    return r, target.mean(0) - r @ source.mean(0)


def _unit_quaternions(rows, key, joints, frame_ids):
    try:
        q = np.asarray([r["native"][key] for r in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Native {key} is missing or ragged") from error
    if q.shape != (len(rows), joints, 4) or not np.isfinite(q).all():
        raise ValueError(f"Native {key} should be {joints} finite {{w,x,y,z}} per frame, got {q.shape}")
    norm = np.abs(np.linalg.norm(q, axis=-1) - 1)
    if norm.max() > 1e-6:
        t, j = np.unravel_index(norm.argmax(), norm.shape)
        raise ValueError(f"Native {key} is not a unit quaternion at frame {frame_ids[t]}, joint {j}")
    flips = negative_steps(q)
    if flips:
        t, j = flips[0]
        raise ValueError(f"Native {key} changes sign at frame {frame_ids[t]}, joint {j} "
                         f"({len(flips)} sign reversals)")
    return q


def check_playback(document, rows):
    """Rebuild native playback from the motion file alone and compare every logged value.

    `document` is a body-only motion with soma_rest and native SOMA
    parameters; `rows` are the preview's frames.jsonl rows for it. Every
    frame needs a native block. Positions must agree to 1 mm (Euclidean),
    rotations to 0.1 degrees, quaternions must be unit length and keep
    their sign from frame to frame. Raises ValueError naming the frame.
    """
    rest = document.get("soma_rest")
    if rest is None:
        raise ValueError("Native playback needs soma_rest in the motion file")
    frames = document["frames"]
    frame_ids = [f["frame"] for f in frames]
    if [r["frame"] for r in rows] != frame_ids:
        raise ValueError("Native playback does not cover exactly the motion's frames")
    missing = [r["frame"] for r in rows if "native" not in r]
    if missing:
        raise ValueError(f"No native playback at frame {missing[0]} ({len(missing)} frames missing)")
    count, joints = len(frames), len(PUBLIC_PARENTS)
    orient = np.asarray(rest["joint_orient"], dtype=np.float64).reshape(joints, 3, 3)
    offsets = np.asarray(rest["rest_offsets_m"], dtype=np.float64)
    soma = [f["soma_incam"] for f in frames]
    local = native_local_rotations([s["global_orient"] for s in soma], [s["body_pose"] for s in soma], orient)
    world = forward_kinematics(local, offsets, [s["transl"] for s in soma])
    camera = np.asarray([f["joints_cam_m"] for f in frames], dtype=np.float64)
    saved_mm = np.linalg.norm(world[:, 1:, :3, 3] - camera, axis=-1).max(axis=1) * 1000
    if not saved_mm.max() <= PLAYBACK_LIMIT_MM:
        raise ValueError(f"Native rotations miss the saved joints by {saved_mm.max():.3f} mm "
                         f"at frame {frame_ids[int(saved_mm.argmax())]}")
    upright_saved = np.asarray([f["joints_upright_m"] for f in frames], dtype=np.float64)
    level_r, level_c, recovered = [], [], False
    for i, f in enumerate(frames):
        if "upright_from_camera" in f:
            level_r.append(np.asarray(f["upright_from_camera"]["rotation"], float).reshape(3, 3))
            level_c.append(np.asarray(f["upright_from_camera"]["offset_m"], float))
        else:
            r, c = fit_rigid(camera[i], upright_saved[i])
            level_r.append(r), level_c.append(c)
            recovered = True
    level_r, level_c = np.asarray(level_r), np.asarray(level_c)
    levelled = np.einsum("tab,tjb->tja", level_r, camera) + level_c[:, None]
    if not worst_joint_mm(levelled, upright_saved) <= PLAYBACK_LIMIT_MM:
        raise ValueError("The levelling does not turn the camera joints into the upright joints")
    expect_p = np.einsum("tab,tjb->tja", level_r, world[..., :3, 3]) + level_c[:, None]
    expect_r = level_r[:, None] @ world[..., :3, :3]

    logged_local = _unit_quaternions(rows, "local_wxyz", joints, frame_ids)
    logged_world = _unit_quaternions(rows, "upright_wxyz", joints, frame_ids)
    try:
        logged_p = np.asarray([r["native"]["upright_m"] for r in rows], dtype=np.float64)
    except (KeyError, ValueError) as error:
        raise ValueError("Native upright_m is missing or ragged") from error
    if logged_p.shape != (count, joints, 3) or not np.isfinite(logged_p).all():
        raise ValueError(f"Native upright_m should be {joints} finite points per frame, got {logged_p.shape}")
    report = {"frames": count, "levelling": "recovered" if recovered else "saved",
              "saved_joints_mm_max": float(saved_mm.max())}
    for name, a, b in (("local_wxyz", matrices_from_wxyz(logged_local), local),
                       ("upright_wxyz", matrices_from_wxyz(logged_world), expect_r)):
        angle = rotation_angle_deg(a, b)
        if not angle.max() <= PLAYBACK_LIMIT_DEG:
            t, j = np.unravel_index(angle.argmax(), angle.shape)
            raise ValueError(f"Native {name} is {angle.max():.3f} degrees off at frame {frame_ids[t]}, joint {j}")
        report[f"{name}_deg_max"] = float(angle.max())
    distance = np.linalg.norm(logged_p - expect_p, axis=-1) * 1000
    if not distance.max() <= PLAYBACK_LIMIT_MM:
        t, j = np.unravel_index(distance.argmax(), distance.shape)
        raise ValueError(f"Native upright_m is {distance.max():.3f} mm off at frame {frame_ids[t]}, joint {j}")
    report["upright_m_mm_max"] = float(distance.max())
    for r, mm in zip(rows, saved_mm):
        logged = r["native"].get("check_vs_saved_mm")
        if logged is None or not abs(logged - mm) <= 0.01:
            raise ValueError(f"Native check_vs_saved_mm disagrees with the rebuilt joints at frame {r['frame']}")
    return report


# ---------------------------------------------------------------------------
# Checking native rotations moved onto the player model (C4).
#
# Kinetica's 22 joints and the SOMA joint each follows (as tools/rig/skin.py
# and BodyMotionLifter read them), and each Kinetica bone's aim joint.
KINETICA_SOMA = [0, 1, 2, 3, 4, 6, 11, 12, 13, 14, 39, 40, 41, 42, 67, 68, 69, 70, 72, 73, 74, 75]
KINETICA_AIM = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 6: 7, 7: 8, 8: 9, 10: 11, 11: 12, 12: 13,
                14: 15, 15: 16, 16: 17, 18: 19, 19: 20, 20: 21}
TRANSFER_LIMIT_DEG = 0.01


def transfer_bones():
    """Aim bones whose two ends are parent and child in SOMA too, so the
    transferred bone must point exactly along GEM-X's; and the rest, where
    SOMA has extra joints in between (the neck: Neck1, Neck2, Head)."""
    exact, spanning = [], []
    for joint, aim in KINETICA_AIM.items():
        s, a = KINETICA_SOMA[joint], KINETICA_SOMA[aim]
        (exact if PARENTS[a] == s else spanning).append((joint, aim))
    return exact, spanning


def check_pitch_playback(document, record, rows):
    """Rebuild native playback on the pitch (calibrated clips) and compare every logged value.

    `document` is the motion file (with soma_rest and native SOMA
    parameters), `record` the run's motion_record.json, and `rows` one dict
    per placed frame: {"frame", "cut", "native"} taken from frames.jsonl.
    Pitch joints come from the camera joints the same way the body lifter
    places them: scale * (q + q_hips * (depth_correction - 1)) turned into
    pitch axes plus the camera centre. They must match the logged pitch_m
    and the record's placed joints to 1 mm; pitch_wxyz must be the camera
    rotations turned into pitch axes to 0.1 degrees, with continuous signs
    within each run of consecutive frames without a cut.
    """
    rest = document.get("soma_rest")
    if rest is None:
        raise ValueError("Native playback needs soma_rest in the motion file")
    placed = {r["frame"]: r["placement"] for r in record["frames"] if r["placement"] is not None}
    if sorted(placed) != [r["frame"] for r in rows]:
        raise ValueError("Native pitch playback does not cover exactly the placed frames")
    if not rows:
        raise ValueError("No placed frames")
    frames = {f["frame"]: f for f in document["frames"]}
    joints = len(PUBLIC_PARENTS)
    orient = np.asarray(rest["joint_orient"], dtype=np.float64).reshape(joints, 3, 3)
    offsets = np.asarray(rest["rest_offsets_m"], dtype=np.float64)
    picked = [frames[r["frame"]] for r in rows]
    soma = [f["soma_incam"] for f in picked]
    local = native_local_rotations([s["global_orient"] for s in soma], [s["body_pose"] for s in soma], orient)
    world = forward_kinematics(local, offsets, [s["transl"] for s in soma])
    camera = np.asarray([f["joints_cam_m"] for f in picked], dtype=np.float64)
    frame_ids = [r["frame"] for r in rows]
    saved_mm = np.linalg.norm(world[:, 1:, :3, 3] - camera, axis=-1).max(axis=1) * 1000
    if not saved_mm.max() <= PLAYBACK_LIMIT_MM:
        raise ValueError(f"Native rotations miss the saved joints by {saved_mm.max():.3f} mm "
                         f"at frame {frame_ids[int(saved_mm.argmax())]}")
    scale = record["body_scale"]
    hips = 1 + document["joint_names"].index("Hips")
    expect_p, expect_r = [], []
    for i, f in enumerate(picked):
        R = np.asarray(f["camera"]["world_to_camera"], dtype=np.float64).reshape(3, 3)
        k = placed[f["frame"]]["depth_correction"]
        p = world[i, :, :3, 3]
        expect_p.append(scale * (p + p[hips] * (k - 1)) @ R + np.asarray(f["camera"]["xyz_m"], dtype=np.float64))
        expect_r.append(R.T[None] @ world[i, :, :3, :3])
    expect_p, expect_r = np.asarray(expect_p), np.asarray(expect_r)
    record_p = np.asarray([placed[i]["joints_pitch_m"] for i in frame_ids], dtype=np.float64)
    report = {"frames": len(rows), "saved_joints_mm_max": float(saved_mm.max())}
    against_record = np.linalg.norm(expect_p[:, 1:] - record_p, axis=-1) * 1000
    if not against_record.max() <= PLAYBACK_LIMIT_MM:
        t, j = np.unravel_index(against_record.argmax(), against_record.shape)
        raise ValueError(f"Rebuilt pitch joints are {against_record.max():.3f} mm from the placed joints "
                         f"at frame {frame_ids[t]}, joint {j + 1}")
    report["placed_joints_mm_max"] = float(against_record.max())
    try:
        logged_p = np.asarray([r["native"]["pitch_m"] for r in rows], dtype=np.float64)
    except (KeyError, ValueError) as error:
        raise ValueError("Native pitch_m is missing or ragged") from error
    if logged_p.shape != expect_p.shape or not np.isfinite(logged_p).all():
        raise ValueError(f"Native pitch_m should be {joints} finite points per frame, got {logged_p.shape}")
    distance = np.linalg.norm(logged_p - expect_p, axis=-1) * 1000
    if not distance.max() <= PLAYBACK_LIMIT_MM:
        t, j = np.unravel_index(distance.argmax(), distance.shape)
        raise ValueError(f"Native pitch_m is {distance.max():.3f} mm off at frame {frame_ids[t]}, joint {j}")
    report["pitch_m_mm_max"] = float(distance.max())
    # Signs are continuous within runs of consecutive frames without a cut.
    runs, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or frame_ids[i] != frame_ids[i - 1] + 1 or rows[i].get("cut"):
            runs.append((start, i))
            start = i
    for name, expect in (("local_wxyz", local), ("pitch_wxyz", expect_r)):
        angles = []
        for a, b in runs:
            q = _unit_quaternions(rows[a:b], name, joints, frame_ids[a:b])
            angles.append(rotation_angle_deg(matrices_from_wxyz(q), expect[a:b]))
        angle = np.concatenate(angles)
        if not angle.max() <= PLAYBACK_LIMIT_DEG:
            t, j = np.unravel_index(angle.argmax(), angle.shape)
            raise ValueError(f"Native {name} is {angle.max():.3f} degrees off at frame {frame_ids[t]}, joint {j}")
        report[f"{name}_deg_max"] = float(angle.max())
    report["runs"] = len(runs)
    for r, mm, placed_mm in zip(rows, saved_mm, against_record.max(axis=1)):
        if not abs(r["native"].get("check_vs_saved_mm", -1) - mm) <= 0.01:
            raise ValueError(f"Native check_vs_saved_mm disagrees with the rebuilt joints at frame {r['frame']}")
        if not abs(r["native"].get("check_vs_placed_mm", -1) - placed_mm) <= 0.01:
            raise ValueError(f"Native check_vs_placed_mm disagrees with the rebuilt joints at frame {r['frame']}")
    return report


def check_transfer(rows):
    """Bone directions of the transferred rig against native playback.

    Rows are frames.jsonl rows of a `--pose native --player-model` run. Each
    exact bone must point along GEM-X's to 0.01 degrees; spanning bones
    are reported, not limited. Links must keep their length to 1 micrometre.
    """
    if not rows or any(r.get("rig") != "native" or "native" not in r for r in rows):
        raise ValueError("Every frame needs a native rig and native playback")
    rig = np.asarray([r["rig_local_m"] for r in rows], dtype=np.float64)
    key = "upright_m" if "upright_m" in rows[0]["native"] else "pitch_m"
    src = np.asarray([r["native"][key] for r in rows], dtype=np.float64)
    if rig.shape != (len(rows), 22, 3) or src.shape[1:] != (len(PUBLIC_PARENTS), 3):
        raise ValueError("Unexpected rig or native shapes")
    frame_ids = [r["frame"] for r in rows]

    def angles(pairs):
        out = {}
        for joint, aim in pairs:
            a = rig[:, aim] - rig[:, joint]
            b = src[:, KINETICA_SOMA[aim] + 1] - src[:, KINETICA_SOMA[joint] + 1]
            # atan2 of |a x b| and a . b stays accurate for tiny angles.
            out[(joint, aim)] = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1)))
        return out

    exact, spanning = transfer_bones()
    report = {"frames": len(rows), "exact_bones": len(exact)}
    worst = max(((float(v.max()), k, int(v.argmax())) for k, v in angles(exact).items()))
    if not worst[0] <= TRANSFER_LIMIT_DEG:
        raise ValueError(f"Transferred bone {worst[1]} is {worst[0]:.4f} degrees off GEM-X's at frame {frame_ids[worst[2]]}")
    report["exact_bone_deg_max"] = worst[0]
    report["spanning_bone_deg"] = {f"{j}->{a}": {"median": float(np.median(v)), "max": float(v.max()),
                                                 "worst_frame": frame_ids[int(v.argmax())]}
                                   for (j, a), v in angles(spanning).items()}
    return report


# ---------------------------------------------------------------------------
# Checking whole-body constraints (C5).
KINETICA_NAMES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
                  "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                  "RightShoulder", "RightArm", "RightForeArm", "RightHand",
                  "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
                  "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
KINETICA_PARENTS = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
C5_STOPS = ("converged", "iteration cap", "no step lowers the cost")
C5_BONE_LIMIT_DEG = 30.0


C6_PLANTED_JOINTS = {"LeftFoot": (0, "heel"), "LeftToeBase": (0, "toe"),
                     "RightFoot": (1, "heel"), "RightToeBase": (1, "toe")}
C6_STATES = ("airborne", "landing", "stance", "toe_pivot", "release")
C6_HELD_LIMIT_M = 0.02    # a fully held sole point stays this close to its anchor
C6_STEP_LIMIT_M = 0.01    # and slides at most this far sideways between two held frames


def _held(row, side, point):
    c = row.get("c6")
    return bool(c) and c[f"{point}_weight"][side] >= 1


def check_c6(rows):
    """Independent checks of a `--plant on` run (C6), on top of check_c5.

    Every frame logs each foot's state and heel/toe weights, the anchors
    in use, and both boots' heel and toe sole points before and after
    planting. A point with weight 1 must sit within C6_HELD_LIMIT_M of its
    anchor, and slide (horizontally) at most C6_STEP_LIMIT_M between two
    consecutive frames where it is held to the same anchor. Any point with weight above 0 must
    name its anchor. Returns slip before and after on those held pairs.
    """
    if not rows or any(r.get("rig") not in ("native_c6", "native_c7") or "c6" not in r for r in rows):
        raise ValueError("Every frame needs a native_c6 rig and its c6 record")
    report = {"frames": len(rows), "held_point_frames": 0}
    worst_anchor = 0.0
    before, after = [], []
    points = [(f, side, pt) for f, side in enumerate(("left", "right")) for pt in ("heel", "toe")]
    for i, r in enumerate(rows):
        c = r["c6"]
        frame = r["frame"]
        for f in range(2):
            if c["state"][f] not in C6_STATES:
                raise ValueError(f"Unknown foot state {c['state'][f]!r} at frame {frame}")
            for key in ("heel_weight", "toe_weight"):
                if not 0 <= c[key][f] <= 1:
                    raise ValueError(f"{key} outside 0..1 at frame {frame}")
            if c["state"][f] == "airborne" and (c["heel_weight"][f] or c["toe_weight"][f]):
                raise ValueError(f"An airborne foot is held at frame {frame}")
        if not all(np.isfinite(c["root_change_m"])):
            raise ValueError(f"Non-finite root change at frame {frame}")
        for f, side, pt in points:
            weight = c[f"{pt}_weight"][f]
            anchor = c["anchors_m"][f"{side}_{pt}"]
            if weight > 0 and anchor is None:
                raise ValueError(f"The {side} {pt} is held with no anchor at frame {frame}")
            if weight < 1:
                continue
            report["held_point_frames"] += 1
            d = float(np.linalg.norm(np.subtract(c["soles_after_m"][side][pt], anchor)))
            worst_anchor = max(worst_anchor, d)
            if not d <= C6_HELD_LIMIT_M:
                raise ValueError(f"The held {side} {pt} is {d * 100:.1f} cm off its anchor at frame {frame}")
            if i == 0 or rows[i - 1]["frame"] != frame - 1:
                continue
            p = rows[i - 1]["c6"]
            if p[f"{pt}_weight"][f] < 1 or p["anchors_m"][f"{side}_{pt}"] != anchor:
                continue
            step = float(np.linalg.norm(np.subtract(c["soles_after_m"][side][pt][:2], p["soles_after_m"][side][pt][:2])))
            if not step <= C6_STEP_LIMIT_M:
                raise ValueError(f"The held {side} {pt} slides {step * 100:.1f} cm into frame {frame}")
            after.append(step)
            before.append(float(np.linalg.norm(np.subtract(c["soles_before_m"][side][pt][:2],
                                                           p["soles_before_m"][side][pt][:2]))))
    report["held_off_anchor_m_max"] = worst_anchor
    if after:
        report["held_slip_m"] = {"pairs": len(after),
                                 "before": {"median": float(np.median(before)), "max": float(np.max(before))},
                                 "after": {"median": float(np.median(after)), "max": float(np.max(after))}}
    return report


C7_TURN_LIMIT_DEG = 30.0   # smoothing turns no bone further than this on any frame
C7_MOVE_LIMIT_M = 0.10     # nor moves the hips, or the foot lock any joint, further than this


def _jerk_mm(rows):
    p = np.asarray([r["rig_local_m"] for r in rows], dtype=np.float64)
    return 1000 * np.linalg.norm(np.diff(p, 3, axis=0), axis=-1)


def check_c7(rows):
    """Independent checks of a `--smooth on` run (C7), on top of check_c5 and check_c6.

    Every frame logs how far smoothing turned the most-changed bone, moved
    the hips, and how far the foot lock then moved any joint to put held
    boots back. Each must be finite and within its limit; the frames must
    be consecutive (one shot). Reports the jerk of the final joints
    (third difference, mm per frame^3) for comparison with an unsmoothed run.
    """
    if not rows or any(r.get("rig") != "native_c7" or "c7" not in r for r in rows):
        raise ValueError("Every frame needs a native_c7 rig and its c7 record")
    worst = {"largest_turn_deg": 0.0, "hips_move_m": 0.0, "foot_lock_move_m": 0.0}
    for i, r in enumerate(rows):
        c = r["c7"]
        if i and r["frame"] != rows[i - 1]["frame"] + 1:
            raise ValueError(f"Smoothed frames are not consecutive at frame {r['frame']}")
        for key in worst:
            v = c[key]
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"Bad {key} at frame {r['frame']}")
            worst[key] = max(worst[key], float(v))
    if not worst["largest_turn_deg"] <= C7_TURN_LIMIT_DEG:
        raise ValueError(f"Smoothing turned a bone {worst['largest_turn_deg']:.1f} degrees")
    for key in ("hips_move_m", "foot_lock_move_m"):
        if not worst[key] <= C7_MOVE_LIMIT_M:
            raise ValueError(f"{key} reaches {worst[key] * 100:.1f} cm")
    jerk = _jerk_mm(rows)
    return {"frames": len(rows), **{f"{k}_max": v for k, v in worst.items()},
            "jerk_mm_per_frame3": {"median": float(np.median(jerk)), "p95": float(np.percentile(jerk, 95))}}


def check_c5(rows):
    """Independent checks of a `--solve on` run (C5).

    Rows are frames.jsonl rows (or the pitch rows) with rig "native_c5".
    The solver may move the pose away from GEM-X's; what it may not do is
    end worse than it started, break a hard limit, stretch a bone, or turn
    a bone further than C5_BONE_LIMIT_DEG from GEM-X's. Its 3D targets are
    rebuilt here from GEM-X's joints (scaled about the ground below the
    hips, k = hips height / GEM-X hips height) and must match the logged
    after-errors to 0.01 mm.
    """
    if not rows or any(r.get("rig") not in ("native_c5", "native_c6", "native_c7") or "c5" not in r or "native" not in r
                       for r in rows):
        raise ValueError("Every frame needs a native_c5 rig, its c5 record and native playback")
    smoothed = rows[0]["rig"] == "native_c7"
    rig = np.asarray([r["rig_local_m"] for r in rows], dtype=np.float64)
    key = "upright_m" if "upright_m" in rows[0]["native"] else "pitch_m"
    src = np.asarray([r["native"][key] for r in rows], dtype=np.float64)
    if rig.shape != (len(rows), 22, 3) or src.shape[1:] != (len(PUBLIC_PARENTS), 3):
        raise ValueError("Unexpected rig or native shapes")
    frame_ids = [r["frame"] for r in rows]
    report = {"frames": len(rows)}
    for i, r in enumerate(rows):
        c = r["c5"]
        if c["stop"] not in C5_STOPS:
            raise ValueError(f"Unknown solver stop {c['stop']!r} at frame {frame_ids[i]}")
        if not c["cost_after"]["total"] <= c["cost_before"]["total"] + 1e-12:
            raise ValueError(f"The solver ended worse than it started at frame {frame_ids[i]}")
        if any(e["hard"] for e in c["limits_after"]):
            raise ValueError(f"A hard joint limit is broken after solving at frame {frame_ids[i]}")
    # Bones keep their length: every link the same length on every frame.
    lengths = np.stack([np.linalg.norm(rig[:, j] - rig[:, p], axis=-1)
                        for j, p in enumerate(KINETICA_PARENTS) if p >= 0], axis=1)
    drift = float(np.max(np.abs(lengths - lengths[0])))
    if not drift <= 1e-6:
        raise ValueError(f"A bone changes length by {drift * 1e6:.2f} micrometres")
    report["link_length_drift_m"] = drift
    # How far each bone turned from GEM-X's.
    exact, _ = transfer_bones()
    worst = (0.0, None, 0)
    deviation = []
    for joint, aim in exact:
        a = rig[:, aim] - rig[:, joint]
        b = src[:, KINETICA_SOMA[aim] + 1] - src[:, KINETICA_SOMA[joint] + 1]
        d = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1)))
        deviation.append(d)
        if d.max() > worst[0]:
            worst = (float(d.max()), (joint, aim), int(d.argmax()))
    if not worst[0] <= C5_BONE_LIMIT_DEG:
        raise ValueError(f"Bone {worst[1]} is {worst[0]:.1f} degrees off GEM-X's at frame {frame_ids[worst[2]]}")
    deviation = np.concatenate(deviation)
    report["bone_deg_from_gemx"] = {"median": float(np.median(deviation)), "p95": float(np.percentile(deviation, 95)),
                                    "max": worst[0], "worst_frame": frame_ids[worst[2]]}
    if smoothed:
        # C7 smooths after the solve, so the c5 record describes the pose
        # before smoothing; the exact target rebuild does not apply.
        return report
    # Rebuild the 3D targets and compare with the logged after-errors.
    hips_src = src[:, 1]
    shift = np.asarray([r["c5"]["pelvis_shift_m"] for r in rows], dtype=np.float64)
    hips = rig[:, 0] - shift
    # C6 may raise or lower the whole body to keep a planted boot where it
    # landed; the targets move with it, but their scale is GEM-X's height.
    planted = np.asarray([r["c6"]["root_change_m"] if "c6" in r else (0.0, 0.0, 0.0) for r in rows], dtype=np.float64)
    k = (hips[:, 2] - planted[:, 2]) / hips_src[:, 2]
    worst_mm = 0.0
    for j, name in enumerate(KINETICA_NAMES):
        target = hips + k[:, None] * (src[:, KINETICA_SOMA[j] + 1] - hips_src)
        error_cm = np.linalg.norm(rig[:, j] - target, axis=-1) * 100
        for i, r in enumerate(rows):
            logged = r["c5"]["target_cm_before_after"].get(name)
            if logged is None and name in C6_PLANTED_JOINTS and _held(r, *C6_PLANTED_JOINTS[name]):
                continue   # C6: a fully held sole point replaces GEM-X's target for its joint
            if logged is None:
                raise ValueError(f"No target error logged for {name} at frame {frame_ids[i]}")
            worst_mm = max(worst_mm, abs(logged[1] - error_cm[i]) * 10)
    if not worst_mm <= 0.01:
        raise ValueError(f"Logged target errors differ from the rebuilt targets by {worst_mm:.4f} mm")
    report["target_rebuild_mm"] = worst_mm
    return report
