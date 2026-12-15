"""Bind Kinetica's red player to a GEM-X motion file. Inputs stay private."""

import argparse
import json
from pathlib import Path
import numpy as np
from rig import glb, native, skin, track


def run(m, video, labels, scale, out):
    if m["schema"] == "kinetica.motion_record/1":
        if scale is not None:
            raise ValueError("The motion record already provides scale. Omit --scale.")
        m, scale = native.read_record(m)
        scale_source = "pitch placement"
    else:
        scale_source = "manual" if scale is not None else "model"
        scale = 1.0 if scale is None else scale
    frames = m["frames"]
    fps = m["video"]["fps"]
    p, centre, rot = skin.read_body(m, scale)
    sole = scale * np.mean([m["rest_height_above_sole_m"][s + "Foot"] for s in ("Left", "Right")])
    bind = skin.bind_pose(p, sole)
    r = skin.orientations(p, bind)
    model = glb.fit(Path(__file__).resolve().parents[1] / "kinetica/assets/Red.glb", bind)
    # Floor from the lowest skinned boot, including the studs. This is a
    # presentation estimate and cannot tell when both feet are airborne.
    v, _, w, _ = model
    feet = [16, 17, 20, 21]
    mask = w[:, feet].sum(1) > 0.9999
    pos = p[:, skin.SOURCE]
    floor = sum(
        w[mask, j][None, :] * ((v[mask] - bind[j]) @ r[:, j, 1].T + pos[:, j, 1]).T for j in feet
    )
    height = -floor.min(1)
    root = height[:, None] * skin.UP
    ball = None
    summary = dict(
        frames=len(frames),
        fps=fps,
        first_frame=frames[0]["frame"],
        size_factor=scale,
        scale_source=scale_source,
        local_axes=["pitch length", "up", "negative pitch width"],
        calibrated_frames=sum(f["camera"]["calibrated"] for f in frames),
        joints=skin.NAMES,
        ground="minimum of boot mesh",
        travel="hips centred",
    )
    if video:
        import cv2

        cap = cv2.VideoCapture(str(video))
        dim = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rate = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if dim != (m["video"]["width"], m["video"]["height"]) or abs(rate - fps) > 1e-4:
            raise ValueError("Video dimensions or frame rate differ from the motion file")
        K = np.array([[f["camera"]["focal_px"], *f["camera"]["principal_px"]] for f in frames])
        root = track.follow_grass(video, frames, centre, rot, K, height)
        summary["travel"] = "local grass optical flow under hips"
        if labels:
            pix = track.observations(video, frames, labels["labels"])
            flight = None
            if "kick_frame" in labels:
                flight = (labels["kick_frame"] - frames[0]["frame"], labels["assumed_vertical_m_s"])
            raw = track.ball_motion(pix, centre, rot, K, root, fps, flight)
            touches = [i - frames[0]["frame"] for i in labels.get("touch_frames", [])]
            boots = (
                sum(
                    w[mask, j][None, :, None]
                    * (pos[:, j, None] + np.einsum("ijk,lk->ilj", r[:, j], v[mask] - bind[j]))
                    for j in (15, 16, 17, 19, 20, 21)
                )
                + root[:, None]
            )
            triangles = model[1]
            faces = (mask.cumsum() - 1)[triangles[mask[triangles].all(1)]]
            final = track.fit_contacts(raw, boots, faces, touches)
            ball = (final, track.spin(final))
            q = ((final - root + centre)[:, None] @ rot.transpose(0, 2, 1))[:, 0]
            error = np.linalg.norm(q[:, :2] / q[:, 2:] * K[:, :1] + K[:, 1:] - pix[:, :2], axis=1)
            summary.update(
                estimated_touch_frames=labels.get("touch_frames", []),
                max_adjustment_m=float(np.linalg.norm(final - raw, axis=1).max()),
                ball_reprojection_px_median=float(np.median(error)),
                ball_reprojection_px_max=float(error.max()),
            )
            summary.update(
                ball_radius_m=track.RADIUS,
                ball_source="template search around interpolated hand labels",
                manual_labels=labels["labels"],
                ball_depth="assumed on turf except estimated flight",
                spin="rolling estimate",
                flight=flight,
                ball_samples=[
                    dict(
                        frame=f["frame"],
                        centre_px=q[:2].tolist(),
                        match=float(q[2]),
                        before_contact_m=before.tolist(),
                        adjustment_m=(x - before).tolist(),
                        position_m=x.tolist(),
                    )
                    for f, q, before, x in zip(frames, pix, raw, ball[0], strict=True)
                ],
            )
    summary["root_local_m"] = root.tolist()
    xyz = pos + root[:, None]
    out.mkdir(parents=True, exist_ok=False)
    glb.write(out / "Red.glb", model, bind)
    glb.write(out / "Play.glb", model, bind, (xyz, r, fps, ball))
    (out / "track.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return xyz, r, ball


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("motion", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--scale", type=float, help="Legacy motion file only. Defaults to original model size"
    )
    ap.add_argument("--video", type=Path, help="same video and frame numbering as motion")
    ap.add_argument(
        "--ball", type=Path, help="JSON with ordered [frame,x,y] seed labels in source pixels"
    )
    a = ap.parse_args()
    if a.ball and not a.video:
        ap.error("Ball observations require the original video")
    run(
        json.loads(a.motion.read_text()),
        a.video,
        json.loads(a.ball.read_text()) if a.ball else None,
        a.scale,
        a.output,
    )
