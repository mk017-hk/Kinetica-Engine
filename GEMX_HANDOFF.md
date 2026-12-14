# Handoff: GEM-X 3D pose trial

For Codex, continuing from Claude. Written while the first GEM-X run was still
going. Read `CLAUDE_HANDOFF.md` and the mandate first. Every rule still
applies:

- no fake progress;
- only weights we could ship commercially;
- never commit video or weights;
- stop and ask before anything that costs money or needs a login;
- plain English for the owner.

## What the owner asked for

The current 3D bodies "don't move like actual players". The owner wants the
animation of shirt **number 42** to match the video as closely as possible,
with every joint located. Unreal Engine will handle playback later
(Milestone 5). The owner chose the route of a single-camera 3D pose model,
which is what Kinetica is meant to do, and said "Try gem-x".

## Why GEM-X

The current GroundLifter puts each body on a flat plane facing the camera, so
the depth of each limb is never measured. GEM-X (NVIDIA) estimates full 3D
motion from a single video.

| Item | Value |
| --- | --- |
| Code | https://github.com/NVlabs/GEM-X, commit `4aef1452e5df171deff4f293c08e643eb450981e`, Apache-2.0 |
| Weights | https://huggingface.co/nvidia/GEM-X, revision `b111f2dcf3ebcf57965fd53499cb645dfa5ba25c`, not gated, no login |
| Body model | SOMA v0.3.3, https://huggingface.co/nvidia/SOMA-X, revision `d281db2d01553f7230c56e764cec00fe27ef23f7`, Apache-2.0 |
| Output | 77 joints, including toes, so feet have a direction at last |

**Weights licence:** the model card says the NVIDIA Open Model License
(commercial use allowed; revocable; needs a notice file; terminates if
guardrails are bypassed or NVIDIA is sued). The `LICENSE` file inside the
weights repo is Apache-2.0. Resolve which one governs before shipping, and ask
the owner whether a lawyer should look.

**GEM-X training data:** NVIDIA's own motion capture plus real footage that
NVIDIA describes as licensed for commercial use. No dataset names are given.

**SOMA training data:** commercially licensed scans (SizeUSA, TripleGangers,
Bones RigPlay), all bought by NVIDIA.

**Detector licence problem (handled):** GEM-X's documented person detector is
YOLOX-X HumanArt. Human-Art is **non-commercial**, so the trial uses our
already-approved `models/yolox_s_coco.onnx` instead. GEM-X decodes its raw
`(1, N, 85)` output natively; the code is in `gem/common/detectors/yolox.py`.

Nothing from GEM-X has gone into `MODELS.md` or the pipeline yet. Do that only
after the owner approves the trial result.

## The clip

- Source: the authorised match (see `FOOTAGE.md`; keep extracts private).
- Frames 91513–91646 at 25 fps (5.4 s). Number 42 (Man City, sky blue)
  receives the ball near the centre circle, dribbles and passes.
- It is the same player as P4 (frames 91563–91574) and P6 (frames
  91576–91596) in the Milestone 4 preview. The local ID reset in between;
  the ground positions carry on without a break.
- He stands about 105–118 px tall in 1080p.
- `follow_crop.py` tracks him with YOLOX-s and cuts a smoothed 360 px square
  that follows him, upscaled to 720 px, so he is the largest person in it.
  GEM-X tracks the largest person. I checked a contact strip: it stays on
  number 42 for all 134 frames.

## How to reproduce

```bash
python3 tools/download_models.py                 # YOLOX-s, checksum-pinned
tools/gemx_trial/setup_and_run.sh /path/to/match.mp4 /outside/repo/gemx cpu
```

The script clones GEM-X at the pinned commit, makes a venv (torch 2.10 CPU,
py-soma-x 0.3.3, onnxruntime), downloads about 7.2 GB of weights at pinned
revisions, cuts the crop, runs

```text
gem-infer motion-video --postprocess --camera-mode static
```

and then runs `compare.py`. Use `cuda` instead of `cpu` on a machine with an
NVIDIA GPU.

`compare.py` writes:

- `joints_world.npy`: `[T,77,3]`, metres, Y up;
- `joints_cam.npy`: camera frame of the crop;
- `report.json`: reprojection error against GEM-X's own 2D observations,
  bone-length stability, standing height, planted-toe speed (foot sliding)
  and hips travel;
- `review.mp4`: the crop with the 3D joints re-projected onto it, beside a
  fixed side view and a top view.

## Result of the first run (the owner has the review video)

- `--camera-mode background` (the default) **failed**: "Background camera
  tracking was lost at the end of the segment". The background is mostly
  plain grass. `setup_and_run.sh` now uses `--camera-mode static`.
- The static run succeeded: 8 min 37 s on 4 CPU cores for 5.4 s of video
  (161 frames at 30 fps).
- **2D fit:** the re-projected joints sit on number 42 in every frame I
  checked. Median 5.3 px, p95 11.0 px against GEM-X's own ViTPose
  observations, in the 720 px crop (about 2.6 px in the original 1080p).
- **Real 3D articulation:** bent knees, torso lean, arms out for balance,
  depth visible from above. The old GroundLifter could not show this.
- Bone lengths are fixed by the SOMA rig: 0.0003 mm change.
- Standing height (head end to lowest toe, median over the clip) reads
  1.67 m, which is probably short. Check whether this is posture or scale.
- **Feet:** GEM-X's own Contact/IK diagnostics give a planted-foot speed of
  0.47 m/s raw and 0.10 m/s after postprocessing (median; p95 0.35 m/s).
  My cruder `compare.py` measure gives left 0.26 and right 0.87 m/s.
  - My measure uses a 3 cm height threshold and world translation, which
    the static-camera assumption corrupts. Trust GEM-X's numbers more.
  - Sliding is **not** solved yet: re-measure after placing the feet with
    our pitch calibration.
- **World path is not trustworthy:** with a static camera, the panning
  broadcast and the moving crop turn into fake player travel (a loop in
  the top view). So `compare.py` now draws both 3D views centred on the
  hips. The fix is to take position from our calibrated GroundLifter, or
  to pass the broadcast camera's rotations with `--camera-mode provided`
  (rotations `[T,3,3]` on the 30 Hz timeline). PitchCalibrator has pan,
  tilt and roll per frame for calibrated frames; the crop offset must also
  be folded into the intrinsics.
- Outputs (scratch only, not in Git): `run/no42_motion.pt`,
  `run/review/{joints_world.npy, joints_cam.npy, report.json, review.mp4}`.

## What to judge

1. **Do the re-projected joints sit on number 42 in every frame?** This is
   the 2D sanity check.
2. **Does the side view look like a footballer moving:** knees bending,
   torso lean, a plant foot when he passes? Compare it with the GroundLifter
   skeleton in `kinetica_preview --start 91563` for the same moment.
3. **Feet:** planted-toe speed should be near zero. Sliding feet are what the
   owner hates most.
4. **Known weak points:**
   - The camera pans and the crop moves. The default `background` camera
     mode estimates rotation from the grass and lines. If it errors, try
     `--camera-mode static`; world translation is then not trustworthy, but
     the body pose still is.
   - The player is small, about 110 px upscaled 2×.
   - GEM-X's world translation is not tied to the pitch. Place the body on
     the pitch with our calibrated GroundLifter position (feet on the grass,
     pitch metres) and use GEM-X only for the articulation and the facing
     direction.
   - Speed: CPU-only is slow. The Mac mini needs CoreML or ONNX export,
     which is not investigated yet. GEM-X lists ONNX/TensorRT for its older
     demo only.

## Next steps if the trial is good (each needs the owner's OK)

1. Send the owner `review.mp4` and a plain-English summary with the numbers.
2. Settle the weights licence question. Add GEM-X, SOMA and ViTPose
   (`vitpose77-dinov3-huge-metrosim`, from the same NVIDIA repo) to
   `MODELS.md` with source, licence and training data, and add them to
   `tools/download_models.py` with SHA-256 pins. Known hashes:
   - `motion_native77_e774_s292175.ckpt`:
     `c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa`
   - `motion_stats_raw.npz`:
     `b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6`
   - Hash the two 3.x GB files after download.
3. Map SOMA-77 to Kinetica's 22 joints. Kinetica name ← SOMA index:

   | Kinetica | SOMA |
   | --- | --- |
   | Hips | 0 |
   | Spine | 1 |
   | Spine1 | 2 |
   | Spine2 | 3 (Chest) |
   | Neck | 4 (Neck1) |
   | Head | 6 |
   | LeftShoulder, LeftArm, LeftForeArm, LeftHand | 11, 12, 13, 14 |
   | RightShoulder, RightArm, RightForeArm, RightHand | 39, 40, 41, 42 |
   | LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase | 67, 68, 69, 70 |
   | RightUpLeg, RightLeg, RightFoot, RightToeBase | 72, 73, 74, 75 |

   The SOMA names are in `gem/motion/frontend/joint_sets.py`, and the
   Kinetica joint list is in `CLAUDE.md`.
4. Feed the 22-joint motion to the existing signal pipeline (foot contact,
   smoothing) and then to Milestone 5's FBX export for the UE5 Mannequin.
5. Milestones 3 (tracking) and 5 (Unreal export) still need the owner's
   go-ahead. Milestone 4 is still awaiting the owner's approval.

## Other open items from earlier

- Ultralytics code still sits in `kinetica/training/scripts/setup_models.py`
  and `ml/dataset_builder/pose_detector.py`. The mandate says delete it.
- The GroundLifter preview: position jitter of 10–50 cm per frame;
  heights read short (median 1.49 m); calibration fails on fast pans.
- Remind the owner to revoke Google Drive link sharing for the match file.
