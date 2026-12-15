#!/usr/bin/env python3
"""Kinetica's 3D body stage: NVIDIA GEM-X on one followed player.

What this does, in plain terms
------------------------------
`kinetica_preview` has already found every person in every frame and, where
the pitch markings allow, measured the broadcast camera exactly. This stage
picks one player, follows their box from frame to frame, and asks GEM-X what
3D pose explains their pixels. GEM-X answers in the camera's own coordinates
(metres; x right, y down, z away from the lens). Kinetica's C++ side then puts
that body on the pitch using the calibrated camera (see BodyMotionLifter).

GEM-X is given Kinetica's own measurements instead of its built-in guesses:
  * the player's box, from Kinetica's detector (GEM-X's own detector was
    trained on Human-Art, which is licensed for non-commercial use only);
  * the real focal length, from calibration (GEM-X's guess assumes an ordinary
    lens, which is far too wide for a zoomed broadcast camera);
  * the camera's real rotation on every frame, from calibration (GEM-X's own
    estimate tracks background texture, and plain grass has too little);
  * the real 25 fps timing, instead of re-timing the clip to 30 fps by
    repeating frames.

Where calibration failed on a frame inside the range, the camera is
interpolated from its calibrated neighbours *only as input* to GEM-X, and the
frame is marked so that nothing downstream places it on the pitch.

It refuses, with a reason, rather than guess: a missing model, a player it
cannot follow, a frame that does not match what the preview saw, or a camera
gap longer than --max-camera-gap.

Usage
-----
  python tools/kinetica_gemx.py VIDEO FRAMES_JSONL OUTPUT_JSON
      (--seed FRAME:LOCAL_ID | --seed-px FRAME:X,Y)
      [--first FRAME] [--last FRAME] [--models models/gemx] [--device cpu]

FRAMES_JSONL is the frames.jsonl written by kinetica_preview for the same
video. LOCAL_ID is the P-number shown on the preview at that frame.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "kinetica.body_motion/1"
CONTACT_NAMES = ["left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist"]
# Joints whose height above the sole matters when a foot is planted.
FOOT_JOINTS = ["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"]


class Refusal(RuntimeError):
    """A clear reason not to produce a result."""


class Stopwatch:
    """Times each step of a run, so every log shows where the time went.

    A step is printed as it starts and again, with how long it took, when it
    ends. `summary()` is one line for the whole run.
    """

    def __init__(self, log):
        self.log = log
        self.started = time.perf_counter()
        self.seconds: dict[str, float] = {}

    @contextmanager
    def step(self, name: str, message: str | None = None):
        if message:
            self.log(message)
        start = time.perf_counter()
        yield
        took = time.perf_counter() - start
        self.seconds[name] = self.seconds.get(name, 0.0) + took
        if message:
            self.log(f"  took {duration(took)}")

    def summary(self) -> str:
        steps = ", ".join(f"{name} {duration(s)}" for name, s in self.seconds.items())
        return f"time: {steps}; in all {duration(time.perf_counter() - self.started)}"


def duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds:02d} s"


# ---------------------------------------------------------------------------
# Reading the preview's measurements
# ---------------------------------------------------------------------------

def load_frames(path: Path) -> dict[int, dict]:
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[int(row["frame"])] = row
    if not rows:
        raise Refusal(f"{path} has no frames")
    if "people_px" not in next(iter(rows.values())):
        raise Refusal(f"{path} has no person boxes; re-run it with the current kinetica_preview")
    frames = sorted(rows)
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise Refusal(f"{path} skips frames; it must be one continuous preview run")
    return rows


def centre(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def height(box) -> float:
    return float(box[3] - box[1])


def seed_box(rows: dict[int, dict], spec: str, pixel: bool) -> tuple[int, np.ndarray]:
    frame_text, _, value = spec.partition(":")
    frame = int(frame_text)
    if frame not in rows:
        raise Refusal(f"seed frame {frame} is not in the preview's frames")
    row = rows[frame]
    if pixel:
        x, y = (float(v) for v in value.split(","))
        boxes = [np.array(b[:4]) for b in row["people_px"]]
        if not boxes:
            raise Refusal(f"no person boxes at seed frame {frame}")
        distances = [np.hypot(*(centre(b) - (x, y))) for b in boxes]
        best = int(np.argmin(distances))
        if distances[best] > height(boxes[best]):
            raise Refusal(f"no person box near pixel ({x:.0f}, {y:.0f}) at frame {frame}")
        return frame, boxes[best]
    local_id = int(value)
    for player in row["players"]:
        if player["id"] == local_id:
            return frame, np.array(player["box_px"])
    raise Refusal(f"no lifted player P{local_id} at frame {frame}; check the preview video")


@dataclass
class Track:
    boxes: dict[int, np.ndarray]
    source: dict[int, str]   # "detected" or "interpolated"


def follow(rows: dict[int, dict], seed_frame: int, seed: np.ndarray, max_missing: int = 2) -> Track:
    """Follow one box forwards and backwards from the seed.

    Each step keeps the nearest box to the previous one. It stops at a shot cut,
    when the nearest box is too far or a different size, or when two boxes are
    close enough that it cannot tell which is the same person (stopping is
    better than silently swapping players). Up to `max_missing` frames without
    a detection are bridged by interpolating the box.
    """
    boxes = {seed_frame: seed}
    source = {seed_frame: "detected"}
    first, last = min(rows), max(rows)
    for step in (1, -1):
        previous, frame, missing = seed, seed_frame, []
        while True:
            # A cut separates this frame from the next one in the step direction.
            crossing = frame + step if step == 1 else frame
            nxt = frame + step
            if not first <= nxt <= last or rows[crossing]["cut"]:
                break
            gate = max(30.0, 0.5 * height(previous))
            options = []
            for b in rows[nxt]["people_px"]:
                b = np.array(b[:4])
                options.append((float(np.hypot(*(centre(b) - centre(previous)))), b))
            options.sort(key=lambda o: o[0])
            found = None
            if options and options[0][0] <= gate:
                d1, candidate = options[0]
                similar = abs(height(candidate) - height(previous)) <= 0.35 * height(previous)
                ambiguous = len(options) > 1 and options[1][0] <= gate and options[1][0] < 1.25 * d1 + 4
                if ambiguous:
                    break
                if similar:
                    found = candidate
            if found is None:
                missing.append(nxt)
                if len(missing) > max_missing:
                    break
                frame = nxt
                continue
            for k, gap in enumerate(missing, start=1):
                t = k / (len(missing) + 1)
                boxes[gap] = previous * (1 - t) + found * t
                source[gap] = "interpolated"
            missing = []
            boxes[nxt], source[nxt] = found, "detected"
            previous, frame = found, nxt
    return Track(boxes, source)


# ---------------------------------------------------------------------------
# The camera GEM-X is told about
# ---------------------------------------------------------------------------

def quaternion(R: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    if np.dot(a, b) < 0:
        b = -b
    d = min(1.0, float(np.dot(a, b)))
    angle = math.acos(d)
    if angle < 1e-9:
        return a
    return (math.sin((1 - t) * angle) * a + math.sin(t * angle) * b) / math.sin(angle)


def cameras(rows: dict[int, dict], frames: list[int], max_gap: int):
    """Per frame: K, world-to-camera R, centre C, and whether it was calibrated."""
    calibrated = [f for f in frames if rows[f]["calibrated"] and "world_to_camera" in rows[f]["camera"]]
    if not calibrated:
        raise Refusal("no frame in the followed range has a calibrated camera")
    K, R, C, known = [], [], [], []
    for f in frames:
        if f in calibrated:
            cam = rows[f]["camera"]
            focal, (cx, cy) = cam["focal_px"], cam["principal_px"]
            K.append([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
            R.append(np.array(cam["world_to_camera"], dtype=np.float64).reshape(3, 3))
            C.append(cam["xyz_m"])
            known.append(True)
            continue
        before = max((c for c in calibrated if c < f), default=None)
        after = min((c for c in calibrated if c > f), default=None)
        if before is None or after is None:
            raise Refusal(f"frame {f} lies outside the calibrated frames; trim the range")
        if after - before - 1 > max_gap:
            raise Refusal(
                f"the camera is unknown for {after - before - 1} frames ({before + 1}-{after - 1}); "
                f"choose a range without a gap longer than {max_gap}")
        t = (f - before) / (after - before)
        a, b = rows[before]["camera"], rows[after]["camera"]
        focal = (1 - t) * a["focal_px"] + t * b["focal_px"]
        cx = (1 - t) * a["principal_px"][0] + t * b["principal_px"][0]
        cy = (1 - t) * a["principal_px"][1] + t * b["principal_px"][1]
        K.append([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
        qa = quaternion(np.array(a["world_to_camera"]).reshape(3, 3))
        qb = quaternion(np.array(b["world_to_camera"]).reshape(3, 3))
        R.append(rotation(slerp(qa, qb, t)))
        C.append(list((1 - t) * np.array(a["xyz_m"]) + t * np.array(b["xyz_m"])))
        known.append(False)
    return np.array(K, dtype=np.float32), np.array(R, dtype=np.float32), np.array(C), known


# ---------------------------------------------------------------------------
# Decoding the same frames the preview saw
# ---------------------------------------------------------------------------

class ClipFrames(Sequence):
    """RGB frames [first, first+count) of a video, decoded on demand."""

    def __init__(self, path: Path, first: int, count: int):
        import cv2
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise Refusal(f"cannot open {path}")
        self.first, self.count, self._next = first, count, None
        self.pts_ms = {}   # the decoder's timestamp for each frame it returned
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        cv2 = self._cv2
        if self._next != index:
            # The same seek kinetica_preview uses, so both decode the same frame.
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, self.first + index)
            if abs(self._capture.get(cv2.CAP_PROP_POS_FRAMES) - (self.first + index)) > 0.5:
                raise Refusal(f"the decoder did not reach frame {self.first + index}")
        ok, bgr = self._capture.read()
        if not ok:
            raise Refusal(f"cannot decode frame {self.first + index}")
        self.pts_ms[index] = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        self._next = index + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def thumbnail(self, index) -> np.ndarray:
        """The same 32x18 grey thumbnail kinetica_preview records as `fingerprint`."""
        cv2 = self._cv2
        grey = cv2.cvtColor(self[index], cv2.COLOR_RGB2GRAY)
        return cv2.resize(grey, THUMBNAIL, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()


THUMBNAIL = (32, 18)


def normalised(thumbnail: np.ndarray) -> np.ndarray:
    """Remove brightness and contrast, which differ between video libraries."""
    centred = thumbnail - thumbnail.mean()
    return centred / max(float(centred.std()), 1e-6)


def check_frames(clip: ClipFrames, rows: dict[int, dict], frames: list[int]) -> dict:
    """Prove that frame i here is the preview's frame i, not a neighbour.

    Two video libraries can disagree about where a seek lands, and neighbouring
    frames look almost the same. So the proof is the decoder's own timestamp:
    every frame decoded here must carry exactly the timestamp the preview
    recorded for it. The pictures are compared as well, to catch a different
    video with the same timing: the run must look like the preview's run, and
    no shift of one or two frames may fit clearly better.
    """
    size = THUMBNAIL[0] * THUMBNAIL[1]
    expected = []
    for f in frames:
        text = rows[f].get("fingerprint", "")
        if len(text) != 2 * size or "pts_ms" not in rows[f]:
            raise Refusal(f"frame {f} has no timestamp or {THUMBNAIL[0]}x{THUMBNAIL[1]} fingerprint; "
                          "re-run kinetica_preview")
        expected.append(normalised(np.frombuffer(bytes.fromhex(text), dtype=np.uint8).astype(np.float64)))
    mine = []
    for i, f in enumerate(frames):
        mine.append(normalised(clip.thumbnail(i)))
        if abs(clip.pts_ms[i] - rows[f]["pts_ms"]) > 0.5:
            raise Refusal(f"frame {f} decodes with timestamp {clip.pts_ms[i]:.1f} ms here but "
                          f"{rows[f]['pts_ms']:.1f} ms in the preview; the seek landed on another frame")

    def difference(i, j):
        return float(np.sqrt(np.mean((mine[i] - expected[j]) ** 2)))

    shifts = {}
    for shift in (-2, -1, 0, 1, 2):
        pairs = [(i, i + shift) for i in range(len(frames)) if 0 <= i + shift < len(frames)]
        shifts[shift] = float(np.mean([difference(i, j) for i, j in pairs]))
    worst = max(difference(i, i) for i in range(len(frames)))
    nearest = min(shifts[s] for s in shifts if s != 0)
    # Unrelated pictures differ by about 1.4 on this scale; the same frame
    # decoded by two libraries by about 0.2.
    if worst > 0.5 or nearest < 0.9 * shifts[0]:
        raise Refusal("the decoded pictures do not match the preview's "
                      f"(mean difference by shift {shifts}, worst unshifted frame {worst:.3f}); "
                      "the video does not match frames.jsonl")
    return {"timestamps_match": True, "mean_difference_by_shift": shifts,
            "worst_frame_difference": worst}


# ---------------------------------------------------------------------------
# GEM-X
# ---------------------------------------------------------------------------

def gemx_paths(models: Path) -> tuple[Path, Path]:
    config = models / "body_video_native77.yaml"
    soma = models / "soma"
    needed = [config, models / "body_s240000.ckpt", models / "vitpose.pth",
              models / "motion_native77_e774_s292175.ckpt", models / "motion_stats_raw.npz",
              soma / "SOMA_neutral.npz", soma / "SOMA_template_rig.usda",
              soma / "SOMA_procedural_transforms.json", soma / "correctives_model.pt"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise Refusal("missing GEM-X files:\n  " + "\n  ".join(missing) +
                      "\nRun: python3 tools/download_models.py --profile gemx")
    return config, soma


def run_gemx(clip, boxes_xyxy, K, R, fps, models: Path, device: str, watch: Stopwatch, static_camera=False):
    with watch.step("loading GEM-X"):
        import torch
        from dataclasses import asdict
        from gem.common.detectors.tracks import smooth_boxes, square_crops
        from gem.common.pose2d import load_native77_detector
        from gem.inference.body_video import body_release, extract_body_features, load_body_video_config
        from gem.inference.camera_motion import camera_motion
        from gem.inference.motion import load_predictor, run_motion
        from gem.motion.api import MotionConditionSpec
        from gem.motion.frontend.joint_sets import get_observation_schema
        from gem.pose.api import load_pose_checkpoint

        config_path, _ = gemx_paths(models)
        config = load_body_video_config(config_path)
        expected = MotionConditionSpec(**config["motion"]["condition_spec"])
        schema = get_observation_schema(expected.observation_joint_set)
        release = body_release(config)
        planned = MotionConditionSpec(f"{release.pose_release_id}:pose_tokens",
                                      config["observations"]["release_id"], schema.name)
        if planned != expected:
            raise Refusal(f"GEM-X model files do not belong together: {planned} != {expected}")
        # GEM-X's own crop rule, applied to Kinetica's boxes.
        xys = square_crops(smooth_boxes(boxes_xyxy.astype(np.float32)), 1.2).astype(np.float32)
        intrinsics = torch.from_numpy(K)

    with watch.step("keypoints", "GEM-X 1/4: 2D keypoints (ViTPose, 77 joints)"):
        observations = config["observations"]
        detector = load_native77_detector(observations["checkpoint"], release_id=observations["release_id"],
                                          device=device, batch_size=observations.get("batch_size", 4))
        keypoints = detector.predict(clip, xys)
        detector_release = detector.release_id
        del detector

    if static_camera:
        with watch.step("camera", "GEM-X 2/4: no calibrated camera; treated as not turning"):
            camera = camera_motion(clip, K, boxes_xyxy, mode="static")
    else:
        with watch.step("camera", "GEM-X 2/4: camera motion from Kinetica's calibration"):
            camera = camera_motion(clip, K, boxes_xyxy, mode="provided", rotations=R)

    with watch.step("body features", "GEM-X 3/4: body features"):
        pose = load_pose_checkpoint(config["pose"]["checkpoint"], release, device=device)
        features, feature_version = extract_body_features(
            clip, xys, intrinsics, pose, batch_size=config["pose"].get("batch_size", 4), device=device)
        del pose
    actual = MotionConditionSpec(feature_version, detector_release, schema.name)
    if actual != expected:
        raise Refusal(f"GEM-X model files do not belong together: {actual} != {expected}")
    count = len(clip)
    sequence = {
        "condition_spec": asdict(actual),
        "length": torch.tensor([count]),
        "f_imgseq": features.unsqueeze(0),
        "kp2d_native77": keypoints.unsqueeze(0),
        "bbx_xys": torch.from_numpy(xys).unsqueeze(0),
        "K_fullimg": intrinsics.unsqueeze(0).clone(),
        "cam_angvel": camera["cam_angvel"].unsqueeze(0),
        # Real timing: GEM-X converts seconds to its own 30 Hz units.
        "frame_times": (torch.arange(count, dtype=torch.float64) / fps).unsqueeze(0),
        "sampling_fps": float(fps),
    }
    with watch.step("motion", "GEM-X 4/4: temporal body motion"):
        predictor = load_predictor(config["motion"]["checkpoint"], config["motion"],
                                   stats_path=config["motion"].get("stats"), device=device)
        result = run_motion(predictor, sequence, device=device)
    return result, keypoints.numpy(), xys


def body_geometry(result, soma: Path):
    """Camera-space joints per frame, and the body's own rest measurements."""
    import torch
    from gem.motion.geometry import MotionGeometry

    geometry = MotionGeometry(str(soma), device="cpu")
    params = result["pred_soma_params_incam"]
    with torch.no_grad():
        joints = geometry(params)["joints"][0].numpy().astype(np.float64)
        rest = {
            "body_pose": torch.zeros_like(params["body_pose"][:, :1]),
            "global_orient": torch.zeros_like(params["global_orient"][:, :1]),
            "transl": torch.zeros_like(params["transl"][:, :1]),
            # The body's shape is the same on every frame; average out rounding.
            "identity_coeffs": params["identity_coeffs"].mean(1, keepdim=True),
            "scale_params": params["scale_params"].mean(1, keepdim=True),
        }
        out = geometry(rest)
    rest_joints = out["joints"][0, 0].numpy().astype(np.float64)
    vertices = out["vertices"][0, 0].numpy().astype(np.float64)
    return joints, rest_joints, vertices


def upright_joints(result, soma: Path, joints_cam: np.ndarray, names: list[str], above_sole: dict):
    """The body standing on a floor, without a pitch: for clips with no calibrated camera.

    GEM-X also estimates the body in a world whose Y axis is "up" (its own
    estimate of gravity, not a measurement). Each frame's camera-space body is
    turned so that estimated up becomes +z, keeping the camera's line of sight
    as the horizontal +x direction, so the body is seen as the camera saw it.
    The broadcast camera stands on a fixed spot, so heights relative to it are
    comparable between frames; the floor is put where the planted feet are.
    Returns joints (x away from the camera, y to its left, z up; x and y
    relative to the hips), and how many centimetres the planted feet disagree
    about where the floor is (a check on the result).
    """
    import torch
    from gem.motion.geometry import MotionGeometry

    geometry = MotionGeometry(str(soma), device="cpu")
    with torch.no_grad():
        world = geometry(result["pred_soma_params_global"])["joints"][0].numpy().astype(np.float64)
    index = {n: i for i, n in enumerate(names)}
    out = np.zeros_like(joints_cam)
    lowest = []
    for t in range(len(joints_cam)):
        # The rotation taking this frame's camera-space body onto the world body.
        a = joints_cam[t] - joints_cam[t].mean(0)
        b = world[t] - world[t].mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(u @ vt))
        to_world = (u @ np.diag([1, 1, d]) @ vt).T
        up = to_world.T @ np.array([0.0, 1.0, 0.0])          # world up, in camera axes
        ahead = np.array([0.0, 0.0, 1.0]) - up * up[2]         # line of sight, levelled
        ahead /= np.linalg.norm(ahead)
        left = np.cross(up, ahead)
        frame = np.stack([ahead, left, up])                    # rows: new x, y, z
        out[t] = joints_cam[t] @ frame.T
        soles = [out[t, index[n], 2] - above_sole[n] for n in FOOT_JOINTS]
        lowest.append(min(soles))
    lowest = np.array(lowest)
    floor = float(np.percentile(lowest, 10))
    out[..., 2] -= floor
    hips = out[:, index["Hips"], :2].copy()
    out[..., :2] -= hips[:, None, :]
    return out, float(np.percentile(lowest, 90) - floor) * 100.0


def rest_measurements(rest_joints, vertices, names):
    index = {n: i for i, n in enumerate(names)}
    up = rest_joints[index["Head"]] - rest_joints[index["Hips"]]
    up /= np.linalg.norm(up)
    heights = vertices @ up
    sole, top = heights.min(), heights.max()
    above = {n: float(rest_joints[index[n]] @ up - sole) for n in FOOT_JOINTS}
    return float(top - sole), above


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("frames_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--seed", help="FRAME:LOCAL_ID, the P-number on the preview at that frame")
    who.add_argument("--seed-px", help="FRAME:X,Y, a pixel on the player at that frame")
    parser.add_argument("--first", type=int, help="first frame to keep (default: as far as followed)")
    parser.add_argument("--last", type=int, help="last frame to keep")
    parser.add_argument("--models", type=Path, default=Path("models/gemx"))
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--body-only", action="store_true",
                        help="for shots with no calibrated camera: measure the body's pose only. No position "
                             "on the pitch, no speed. The lens is assumed (see --focal-px) and 'up' is GEM-X's estimate")
    parser.add_argument("--focal-px", type=float,
                        help="with --body-only: focal length in pixels (default: the picture's diagonal, GEM-X's own guess)")
    parser.add_argument("--max-camera-gap", type=int, default=25,
                        help="longest run of uncalibrated frames bridged as GEM-X input (default 25)")
    args = parser.parse_args(argv)

    def log(message):
        print(message, flush=True)

    if args.output.exists():
        raise Refusal(f"{args.output} exists; choose a new file")
    gemx_paths(args.models)
    watch = Stopwatch(log)
    with watch.step("following"):
        rows = load_frames(args.frames_jsonl)
        seed_frame, seed = seed_box(rows, args.seed or args.seed_px, pixel=args.seed is None)
        track = follow(rows, seed_frame, seed)
        followed = sorted(track.boxes)
        log(f"followed frames {followed[0]}-{followed[-1]} ({len(followed)} frames, "
            f"{sum(s == 'interpolated' for s in track.source.values())} bridged)")

        # Keep the followed span inside the requested range and between the first
        # and last calibrated frames, so no camera is invented at either end.
        keep = [f for f in followed if (args.first is None or f >= args.first) and
                (args.last is None or f <= args.last)]
        calibrated = [f for f in keep if rows[f]["calibrated"]]
        if args.focal_px is not None and not args.body_only:
            raise Refusal("--focal-px is only for --body-only; otherwise the lens comes from calibration")
        if args.body_only:
            if not keep:
                raise Refusal("the player was not followed inside the requested range")
            frames = list(range(keep[0], keep[-1] + 1))
        elif not calibrated:
            raise Refusal("the followed player is never seen by a calibrated camera in this range "
                          "(--body-only measures the pose alone, without the pitch)")
        else:
            frames = list(range(calibrated[0], calibrated[-1] + 1))
        if len(frames) < 8:
            raise Refusal(f"only {len(frames)} usable frames; GEM-X needs a longer clip")
        if not args.body_only:
            K, R, C, known = cameras(rows, frames, args.max_camera_gap)
            log(f"GEM-X range {frames[0]}-{frames[-1]}: {len(frames)} frames, {sum(known)} with a calibrated camera")

    with watch.step("checking frames"):
        clip = ClipFrames(args.video, frames[0], len(frames))
        alignment = check_frames(clip, rows, frames)
        shifts = alignment["mean_difference_by_shift"]
        log("decoded frames line up with the preview: mean difference "
            + ", ".join(f"{s:+d}: {v:.3f}" for s, v in shifts.items()))
    if args.body_only:
        focal = args.focal_px if args.focal_px is not None else float(np.hypot(clip.width, clip.height))
        if not focal > 0:
            raise Refusal("--focal-px must be positive")
        K = np.tile(np.array([[focal, 0, clip.width / 2], [0, focal, clip.height / 2], [0, 0, 1]],
                             dtype=np.float32), (len(frames), 1, 1))
        R = np.tile(np.eye(3, dtype=np.float32), (len(frames), 1, 1))
        C = np.zeros((len(frames), 3))
        known = [False] * len(frames)
        log(f"body only, frames {frames[0]}-{frames[-1]}: {len(frames)} frames, no pitch camera; "
            f"assumed focal length {focal:.0f} px")
    boxes = np.array([track.boxes[f] for f in frames], dtype=np.float32)
    result, keypoints, xys = run_gemx(clip, boxes, K, R, clip.fps, args.models, args.device, watch,
                                      static_camera=args.body_only)

    with watch.step("joints", "Reconstructing joints (SOMA body model)"):
        from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES
        from gem.motion.postprocess.contact import SOMA_CONTACT_JOINT_IDS
        import torch
        names = list(SOMA77_JOINT_NAMES)
        # The joint each contact output describes: "planted" means that joint is
        # still, as GEM-X was trained to predict.
        contact_joints = [names[i] for i in SOMA_CONTACT_JOINT_IDS]
        if len(contact_joints) != len(CONTACT_NAMES):
            raise Refusal("this GEM-X version reports a different set of contacts")
        _, soma = gemx_paths(args.models)
        joints, rest_joints, vertices = body_geometry(result, soma)
        standing, above_sole = rest_measurements(rest_joints, vertices, names)
        contacts = torch.sigmoid(result["static_conf_logits"][0]).numpy()
        upright = floor_spread_cm = None
        if args.body_only:
            upright, floor_spread_cm = upright_joints(result, soma, joints, names, above_sole)

    # How well GEM-X's 3D joints land on its own 2D observations.
    projected = joints[..., :2] / joints[..., 2:3] * K[:, None, [0, 1], [0, 1]] + K[:, None, [0, 1], [2, 2]]
    # Fingers ("LeftHandThumb1", ...) are too small to judge at broadcast range.
    body = [i for i, n in enumerate(names)
            if not (n.startswith(("LeftHand", "RightHand")) and n not in ("LeftHand", "RightHand"))]
    error = np.linalg.norm(projected[:, body] - keypoints[:, body, :2], axis=-1)
    confident = keypoints[:, body, 2] > 0.5

    try:
        repo = Path(__import__("gem").__file__).resolve().parents[1]
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except Exception:  # an installed wheel has no git history
        commit = None

    out = {
        "schema": SCHEMA,
        "video": {"file": args.video.name, "fps": clip.fps, "width": clip.width, "height": clip.height},
        "seed": {"frame": seed_frame, "spec": args.seed or args.seed_px},
        "model": {
            "name": "NVIDIA GEM-X Body Motion (native77, final775)",
            "code_commit": commit,
            "observations": "vitpose77-dinov3-huge-metrosim-256x192-v1",
            "body_model": "SOMA 0.3.3",
            "boxes": "Kinetica YOLOX-s COCO, followed by tools/kinetica_gemx.py",
            "camera": ("none: assumed focal length, camera treated as not turning, up from GEM-X's estimate"
                       if args.body_only else "Kinetica calibration (provided rotations and focal length)"),
        },
        "body_only": bool(args.body_only),
        "joint_names": names,
        "contact_names": CONTACT_NAMES,
        "contact_joints": contact_joints,
        "rest_standing_height_m": standing,
        "rest_height_above_sole_m": above_sole,
        "diagnostics": {
            "followed_frames": [followed[0], followed[-1]],
            "frames_with_calibrated_camera": int(sum(known)),
            "frames_bridged_camera": int(len(known) - sum(known)),
            "frames_bridged_box": int(sum(track.source[f] == "interpolated" for f in frames)),
            "reprojection_px_median": float(np.median(error[confident])),
            "reprojection_px_p95": float(np.percentile(error[confident], 95)),
            "frame_alignment": alignment,
        },
        "frames": [],
    }
    for i, f in enumerate(frames):
        out["frames"].append({
            "frame": f,
            "box_px": [round(float(v), 2) for v in boxes[i]],
            "box_source": track.source[f],
            "camera": {
                "calibrated": bool(known[i]),
                "focal_px": float(K[i, 0, 0]),
                "principal_px": [float(K[i, 0, 2]), float(K[i, 1, 2])],
                "xyz_m": [float(v) for v in C[i]],
                "world_to_camera": [float(v) for v in R[i].ravel()],
            },
            "contact_prob": [round(float(v), 4) for v in contacts[i]],
            "joints_cam_m": [[round(float(v), 5) for v in j] for j in joints[i]],
        })
        if upright is not None:
            out["frames"][-1]["joints_upright_m"] = [[round(float(v), 5) for v in j] for j in upright[i]]
    if floor_spread_cm is not None:
        out["diagnostics"]["floor_disagreement_cm"] = round(floor_spread_cm, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out), encoding="utf-8")
    d = out["diagnostics"]
    log(f"wrote {args.output}: {len(frames)} frames, rest height {standing:.2f} m, "
        f"2D fit median {d['reprojection_px_median']:.1f} px (p95 {d['reprojection_px_p95']:.1f})")
    log(watch.summary())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refusal as why:
        print(f"kinetica_gemx refused: {why}", file=sys.stderr)
        sys.exit(1)
