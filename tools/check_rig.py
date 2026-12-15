"""Reconstruct every joint and ball keyframe from the saved GLB and check the fit."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rig import glb, native, skin


def check(motion, folder):
    m = json.loads(motion.read_text())
    track = json.loads((folder / "track.json").read_text())
    if m["schema"] == "kinetica.motion_record/1":
        m, scale = native.read_record(m)
        if track["size_factor"] != scale:
            raise ValueError("Rig scale does not match the motion record")
    p, _, _ = skin.read_body(m, track["size_factor"])
    doc, read = glb.unpack(folder / "Play.glb")
    nodes = doc["nodes"]
    sk = doc["skins"][0]
    if [nodes[i]["name"] for i in sk["joints"]] != skin.NAMES:
        raise ValueError("Joint names changed")
    channels = {}
    anim = doc["animations"][0]
    for channel in anim["channels"]:
        s = anim["samplers"][channel["sampler"]]
        np.testing.assert_allclose(
            read(s["input"]).ravel(), np.arange(len(p)) / m["video"]["fps"], atol=1e-6
        )
        channels[channel["target"]["node"], channel["target"]["path"]] = read(s["output"])
    pos = []
    rot = []
    for i, parent in enumerate(skin.PARENTS):
        q = channels[i, "rotation"]
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
        r = Rotation.from_quat(q).as_matrix()
        t = channels[i, "translation"]
        if i:
            if i not in nodes[parent]["children"]:
                raise ValueError("Wrong parent")
            t = pos[parent] + (rot[parent] @ t[:, :, None])[:, :, 0]
            r = rot[parent] @ r
        pos.append(t)
        rot.append(r)
    actual = np.stack(pos, axis=1)
    if "root_local_m" in track:
        np.testing.assert_allclose(actual[:, 0], track["root_local_m"], atol=1e-6)
    error = np.linalg.norm(actual - actual[:, :1] - p[:, skin.SOURCE], axis=2)
    if error.max() > 1e-5:
        raise ValueError("Relative joint positions changed")
    for i, vector in [
        (5, (p[:, 9] + p[:, 10]) / 2 - p[:, 6]),
        (16, p[:, 70] - p[:, 69]),
        (20, p[:, 75] - p[:, 74]),
    ]:
        if ((rot[i][:, :, 2] * vector).sum(1) <= 0).any():
            raise ValueError(f"Backwards {skin.NAMES[i]}")
    attr = doc["meshes"][0]["primitives"][0]["attributes"]
    weights = read(attr["WEIGHTS_0"])
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
    if weights.min() < 0 or read(attr["JOINTS_0"]).max() >= len(pos):
        raise ValueError("Bad skin weights or joints")
    delta = np.array(rot)[:, 1:] @ np.array(rot)[:, :-1].transpose(0, 1, 3, 2)
    angle = np.degrees(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).max()
    report = dict(
        frames=len(p),
        joint_count=len(pos),
        max_joint_roundtrip_m=float(error.max()),
        largest_joint_turn_degrees=float(angle),
    )
    if "ball_samples" in track:
        index = next(i for i, n in enumerate(nodes) if n["name"] == "Ball")
        if index not in doc["scenes"][0]["nodes"] or "skin" in nodes[index]:
            raise ValueError("Ball must be independent")
        np.testing.assert_allclose(
            channels[index, "translation"],
            [s["position_m"] for s in track["ball_samples"]],
            atol=1e-6,
        )
        if "manual_labels" in track:
            samples = track["ball_samples"]
            if [s["frame"] for s in samples] != [f["frame"] for f in m["frames"]]:
                raise ValueError("Ball sample times do not match player")
            offsets = np.array([s["adjustment_m"] for s in samples])
            np.testing.assert_allclose(
                np.array([s["before_contact_m"] for s in samples]) + offsets,
                [s["position_m"] for s in samples], atol=1e-8)
            np.testing.assert_allclose(np.linalg.norm(offsets, axis=1).max(), track["max_adjustment_m"])
        report["ball_frames"] = len(channels[index, "rotation"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("motion", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    print(json.dumps(check(args.motion, args.folder), indent=2))
