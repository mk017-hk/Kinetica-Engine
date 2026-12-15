"""Fit the authored red footballer to a Kinetica body_motion/1 clip, metres, Y up."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

NAMES = "Hips Spine Spine1 Spine2 Neck Head LeftShoulder LeftArm LeftForeArm LeftHand RightShoulder RightArm RightForeArm RightHand LeftUpLeg LeftLeg LeftFoot LeftToeBase RightUpLeg RightLeg RightFoot RightToeBase".split()
PARENTS = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
SOURCE = [0, 1, 2, 3, 4, 6, 11, 12, 13, 14, 39, 40, 41, 42, 67, 68, 69, 70, 72, 73, 74, 75]
SOMA = "Hips Spine1 Spine2 Chest Neck1 Head LeftShoulder LeftArm LeftForeArm LeftHand RightShoulder RightArm RightForeArm RightHand LeftLeg LeftShin LeftFoot LeftToeBase RightLeg RightShin RightFoot RightToeBase".split()
BASIS = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
UP = np.array([0.0, 1.0, 0.0])


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-7) or not np.isfinite(norm).all():
        raise ValueError("Degenerate bone or orientation cue")
    return x / norm


def axes(x, y):
    y = unit(y)
    z = unit(np.cross(x, y))
    return np.stack([np.cross(y, z), y, z], axis=-1)


def rotate(axis, angle):
    return Rotation.from_euler(axis, angle).as_matrix()


def read_body(m, scale):
    if m["schema"] != "kinetica.body_motion/1" or scale <= 0 or m["video"]["fps"] <= 0:
        raise ValueError("Need body_motion/1, positive scale and fps")
    names = m["joint_names"]
    if (
        len(names) != 77
        or [names[i] for i in SOURCE] != SOMA
        or [names[i] for i in [7, 9, 10, 26, 54, 71, 76]]
        != [
            "HeadEnd",
            "LeftEye",
            "RightEye",
            "LeftHandMiddle3",
            "RightHandMiddle3",
            "LeftToeEnd",
            "RightToeEnd",
        ]
    ):
        raise ValueError("Wrong SOMA joint order")
    frames = m["frames"]
    if len(frames) < 2 or any(f["frame"] != frames[0]["frame"] + i for i, f in enumerate(frames)):
        raise ValueError("Need consecutive source frames")
    cam = np.array([f["joints_cam_m"] for f in frames], float)
    r = np.array([f["camera"]["world_to_camera"] for f in frames]).reshape(-1, 3, 3) @ BASIS.T
    if (
        cam.shape != (len(frames), 77, 3)
        or not np.isfinite(cam).all()
        or (cam[:, :, 2] <= 0).any()
        or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4)
        or (np.linalg.det(r) < 0).any()
    ):
        raise ValueError("Invalid camera or joints")
    xyz = cam @ r * scale
    return xyz - xyz[:, :1], xyz[:, 0], r


def bind_pose(p, sole):
    # Refit segment lengths to this subject. Preserve the slight A stance
    # of the original red model and its +Z forward convention.
    def length(a, b):
        return np.median(np.linalg.norm(p[:, a] - p[:, b], axis=-1))

    b = np.zeros((22, 3))
    leg = length(67, 68) + length(68, 69)
    hip_drop = np.sqrt(max(0, length(0, 67) ** 2 - (length(67, 72) / 2) ** 2))
    b[0, 1] = sole + leg / np.hypot(1, 0.055) + hip_drop
    for i in range(1, 6):
        b[i] = b[i - 1] + UP * length(SOURCE[i - 1], SOURCE[i])
    for s, i, a, l in [(1, 6, 11, 67), (-1, 10, 39, 72)]:
        b[i] = b[3] + [
            s * length(11, 39) / 2,
            np.sqrt(length(3, a) ** 2 - (length(11, 39) / 2) ** 2),
            0,
        ]
        b[i + 1] = b[i] + unit(np.array([s, -0.13, 0])) * length(a, a + 1)
        for k in (2, 3):
            b[i + k] = b[i + k - 1] + unit(np.array([0.34 * s, -1, 0])) * length(a + k - 1, a + k)
        j = i + 8
        b[j] = b[0] + [s * length(67, 72) / 2, -hip_drop, 0]
        for k in (1, 2):
            b[j + k] = b[j + k - 1] + unit(np.array([0.055 * s, -1, 0])) * length(l + k - 1, l + k)
        b[j + 3] = b[j + 2] + unit(np.array([0, -0.325, 1])) * length(l + 2, l + 3)
    return b


def orientations(p, b):
    """Global rotations from the bind stance. Eyes and toes resolve facing."""
    r = np.zeros((len(p), 22, 3, 3))
    hips = p[:, 67] - p[:, 72]
    shoulder = p[:, 12] - p[:, 40]
    for i in range(4):
        r[:, i] = axes(hips * (1 - i / 3) + shoulder * (i / 3), p[:, i + 1] - p[:, i])
    eyes = p[:, 9] - p[:, 10]
    r[:, 4] = axes(shoulder, p[:, 6] - p[:, 4])
    r[:, 5] = axes(eyes, p[:, 7] - p[:, 6])
    gaze = (p[:, 9] + p[:, 10]) / 2 - p[:, 6]
    if ((r[:, 5, :, 2] * gaze).sum(axis=1) <= 0).any():
        raise ValueError("Face points away from eye landmarks")
    for s, i, a, l in [(1, 6, 11, 67), (-1, 10, 39, 72)]:
        # Align each segment's long axis. The torso supplies the twist cue.
        collar = unit(s * (p[:, a + 1] - p[:, a]))
        up = unit(np.cross(r[:, 3, :, 2], collar))
        r[:, i] = axes(collar, up) @ rotate("z", s * np.arctan(0.13))
        # Use the index-to-pinky line for hand roll. A chest-based cue
        # becomes singular when the hand points straight ahead.
        arm_y = unit(p[:, a + 1] - p[:, a + 2])
        upper = axes(np.cross(arm_y, r[:, 3, :, 2]), arm_y)
        fore_y = unit(p[:, a + 2] - p[:, a + 3])
        # Transport the upper-arm axis along the elbow's shortest rotation.
        bend = np.cross(arm_y, fore_y)
        arc = Rotation.from_quat(np.column_stack((bend, 1 + (arm_y * fore_y).sum(1)))).as_matrix()
        hand_y = p[:, a + 3] - p[:, a + 15]
        hand = axes(np.cross(hand_y, p[:, a + 9] - p[:, a + 24]), hand_y)
        for k, orient in enumerate([upper, arc @ upper, hand], 1):
            r[:, i + k] = orient @ rotate("z", -s * np.arctan(0.34))
        j = i + 8
        foot = p[:, l + 3] - p[:, l + 2]
        left = unit(np.cross(p[:, l + 1] - p[:, l + 2], foot))
        for k in (0, 1):
            r[:, j + k] = axes(left + unit(hips), p[:, l + k] - p[:, l + k + 1]) @ rotate(
                "z", -s * np.arctan(0.055)
            )
        for k, z, slope in [(2, foot, 0.325), (3, p[:, l + 4] - p[:, l + 3], 0.21)]:
            r[:, j + k] = axes(left, np.cross(z, left)) @ rotate("x", -np.arctan(slope))
    return r


def fit_piece(name, vertices, b):
    """Register each authored section, then blend it across adjacent joints."""
    v = vertices.astype(float).copy()
    x, y, z = v.copy().T
    w = np.zeros((len(y), 22))
    side = 1 if name.endswith(".L") else -1
    kind = name.split(".")[0]
    a = 7 if side == 1 else 11
    l = a + 7
    width = b[7, 0] / 0.18

    def blend(t, knots, ids):
        for k, i in enumerate(ids):
            w[:, i] += np.interp(t, knots, np.eye(len(ids))[k])

    if kind in ("Head", "Ear"):
        v = (v - [0, 1.637, 0]) * (b[5, 1] - b[4, 1]) / 0.145 + b[5]
        w[:, 5] = 1
    elif kind in ("Neck", "Shirt", "Waist"):
        v[:, 0] *= width
        v[:, 1] = np.interp(
            y,
            [0.86, 0.96, 1.04, 1.51, 1.56, 1.662],
            [b[14, 1] - 0.1, b[14, 1], b[0, 1], b[7, 1], b[4, 1], b[5, 1] - 0.01],
        )
        if kind == "Neck":
            blend(y, [1.49, 1.56, 1.652], [3, 4, 5])
        else:
            blend(v[:, 1], b[:4, 1], [0, 1, 2, 3])
            for sign, j in [(1, 7), (-1, 11)]:
                influence = (
                    np.clip((sign * x - 0.115) / 0.095, 0, 1)
                    * np.clip((y - 1.36) / 0.15, 0, 1)
                    * 0.63
                )
                w *= 1 - influence[:, None]
                w[:, j] += influence * 0.65
                w[:, j - 1] += influence * 0.35
    elif kind in ("Sleeve", "Arm", "Thigh", "Shin"):
        arms = kind in ("Sleeve", "Arm")
        if arms:
            top, mid, end, lean, start, i = 1.51, 1.205, 0.942, 0.34, 0.18, a
            blend(
                -y, [-1.56, -1.47, -1.26, -1.15, -0.99, -0.90], [a - 1, a, a, a + 1, a + 1, a + 2]
            )
        else:
            top, mid, end, lean, start, i = 0.96, 0.537, 0.093, 0.055, 0.092, l
            blend(-y, [-1.044, -0.875, -0.59, -0.485, -0.14, -0.06], [0, l, l, l + 1, l + 1, l + 2])
        k = np.where(y >= mid, i, i + 1)
        t = np.where(y >= mid, (top - y) / (top - mid), (mid - y) / (mid - end))
        centre = b[k] + (b[k + 1] - b[k]) * t[:, None]
        v = centre + np.column_stack([x - side * (start + (top - y) * lean), y * 0, z]) * width
    elif kind == "Boot" or kind.startswith("Stud"):
        v = (v - [side * 0.139, 0.093, 0]) * [width, b[l + 2, 1] / 0.093, b[l + 3, 2] / 0.13] + b[
            l + 2
        ]
        blend(z, [0.076, 0.178], [l + 2, l + 3])
    else:
        raise ValueError(name)
    return v, w
