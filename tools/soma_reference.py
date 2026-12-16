"""Check Kinetica's native rotation decoder against SOMA itself (C3).

Run with the GEM-X environment on a motion.json that carries GEM-X's native
parameters (written by tools/kinetica_gemx.py):

    .venv-gemx/bin/python tools/soma_reference.py motion.json reference.json

It evaluates the pinned SOMA body model twice: with each frame's own body
shape (exactly how kinetica_gemx.py made joints_cam_m) and with one shape
for the clip (the mean, as GEM-X's own two-phase runtime does). It then
decodes the same axis-angles with tools/rig/native.py, which uses only
SOMA's joint orientations and rest offsets, and reports how far apart the
two are. The output is a private reference file: rest orientations and
offsets, SOMA's posed transforms and the measured disagreements. It holds
derived motion, so keep it out of Git.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig import native  # noqa: E402

KEYS = ("global_orient", "body_pose", "transl", "identity_coeffs", "scale_params")


def stack(motion):
    frames = motion["frames"]
    if not frames or any("soma_incam" not in f for f in frames):
        raise ValueError("Every frame needs GEM-X's native parameters (soma_incam)")
    native.validate_layout(motion)
    return {k: np.array([f["soma_incam"][k] for f in frames], dtype=np.float32) for k in KEYS}


def evaluate(geometry, params, per_frame_shape):
    """SOMA's own joints (T, 77, 3) and public transforms (T, 78, 4, 4)."""
    import torch
    count = len(params["transl"])
    joints, transforms = [], []
    with torch.no_grad():
        for start in range(0, count, geometry.chunk_size):
            stop = min(start + geometry.chunk_size, count)
            values = {}
            for k in KEYS:
                a = torch.from_numpy(params[k])
                if k in ("identity_coeffs", "scale_params") and not per_frame_shape:
                    a = a.mean(0, keepdim=True).expand(count, -1)
                values[k] = a[start:stop]
            out = geometry.body_model(**values, pose2rot=True, return_joints_only=True,
                                      repose_to_bind_pose=True)
            joints.append(out["joints"].double().numpy())
            transforms.append(out["transforms"].double().numpy())
    return np.concatenate(joints), np.concatenate(transforms)


def compare(decoded, reference):
    position_mm = np.linalg.norm(decoded[..., :3, 3] - reference[..., :3, 3], axis=-1) * 1000
    angle_deg = native.rotation_angle_deg(decoded[..., :3, :3], reference[..., :3, :3])
    worst = np.unravel_index(np.argmax(position_mm), position_mm.shape)
    worst_angle = np.unravel_index(np.argmax(angle_deg), angle_deg.shape)
    return {"position_mm_max": float(position_mm.max()),
            "position_mm_median": float(np.median(position_mm)),
            "angle_deg_max": float(angle_deg.max()),
            "worst_position": [int(worst[0]), (["Root"] + native.NAMES)[worst[1]]],
            "worst_angle": [int(worst_angle[0]), (["Root"] + native.NAMES)[worst_angle[1]]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models/gemx"))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError(f"{args.output} exists; choose a new file")
    motion = json.loads(args.motion.read_text(encoding="utf-8"))
    params = stack(motion)
    frames = [f["frame"] for f in motion["frames"]]

    import torch
    from gem.motion.geometry import MotionGeometry
    torch.set_grad_enabled(False)
    geometry = MotionGeometry(str(args.models / "soma"), device="cpu")
    per_frame_joints, per_frame = evaluate(geometry, params, per_frame_shape=True)
    static_joints, static = evaluate(geometry, params, per_frame_shape=False)
    runtime = geometry.body_model.runtime
    orient = runtime.procedural_transforms.source_joint_orient.double().cpu().numpy()
    if runtime.batched_skinning.source_global_translation_joint_idx != 1:
        raise ValueError("SOMA no longer translates Hips (public joint 1)")
    if list(runtime.public_joint_names) != ["Root"] + native.NAMES:
        raise ValueError("SOMA's public joints differ from tools/rig/native.py")
    if not np.allclose(orient[0], np.eye(3), atol=1e-6):
        raise ValueError("SOMA's virtual Root is not at the identity")

    saved = np.array([f["joints_cam_m"] for f in motion["frames"]])
    file_mm = np.linalg.norm(per_frame_joints - saved, axis=-1) * 1000

    # Rest offsets read back from SOMA's own posed transforms. With one shape
    # they must be the same on every frame whatever the pose.
    offsets_frame = native.rest_offsets(per_frame)
    offsets_static = native.rest_offsets(static)
    static_spread_mm = float(np.abs(offsets_static[:, 2:] - offsets_static[0, 2:]).max() * 1000)
    offsets = offsets_static[0]

    local = native.native_local_rotations(params["global_orient"], params["body_pose"], orient)
    decoded_static = native.forward_kinematics(local, offsets, params["transl"])
    decoded_frame = native.forward_kinematics(local, offsets_frame, params["transl"])
    shape_mm = np.linalg.norm(static_joints - per_frame_joints, axis=-1) * 1000
    identity = params["identity_coeffs"]
    scale = params["scale_params"]

    report = {
        "frames": [frames[0], frames[-1]],
        "file_vs_soma_per_frame_shape_mm_max": float(file_mm.max()),
        "decoder_vs_soma_static_shape": compare(decoded_static, static),
        "decoder_vs_soma_per_frame_shape": compare(decoded_frame, per_frame),
        "static_offsets_change_with_pose_mm_max": static_spread_mm,
        "per_frame_shape_vs_static_joint_mm": {
            "median": float(np.median(shape_mm)), "p95": float(np.percentile(shape_mm, 95)),
            "max": float(shape_mm.max()),
            "worst_frame": int(frames[int(np.argmax(shape_mm.max(1)))])},
        "identity_coeffs_spread_max": float(np.abs(identity - identity.mean(0)).max()),
        "scale_params_spread_max": float(np.abs(scale - scale.mean(0)).max()),
        "joint_orient_max_from_identity": float(np.abs(orient - np.eye(3)).max()),
    }
    out = {
        "schema": "kinetica.soma_reference/1",
        "source": {"motion": args.motion.name, "frames": frames,
                   "pts_ms": [f.get("pts_ms") for f in motion["frames"]]},
        "space": "GEM-X camera axes (x right, y down, z away), metres, column vectors",
        "public_joint_names": ["Root"] + native.NAMES,
        "public_parents": native.PUBLIC_PARENTS,
        "convention": "L[j] = O[parent]^T exp(aa[j]) O[j]; world[j] = world[parent] [L[j] | t[j]]; "
                      "t[Hips] = transl; Root identity",
        "joint_orient": orient.reshape(len(orient), 9).tolist(),
        "rest_offsets_m": offsets.tolist(),
        "soma_static_world": static.reshape(len(static), -1, 16).tolist(),
        "report": report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as why:
        print(f"soma_reference refused: {why}", file=sys.stderr)
        sys.exit(1)
