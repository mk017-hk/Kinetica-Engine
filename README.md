# Kinetica Engine

Kinetica turns football broadcast video into 3D animation of each player. The
goal is game-ready clips for the UE5 Mannequin with no foot sliding, jitter or
popping. The engine is C++20, with one Python stage for the 3D body model. It
runs on a CPU; a GPU is optional. Apple Silicon (with CoreML) and Windows are
targets that still need on-device testing.

What works today (Milestone 4):

- **One program, video in, game animation out.** `kinetica` is an editor
  window: drop a video on it and it runs every stage. It finds the people,
  you click the player to follow, GEM-X reads their body, and Kinetica
  builds and checks the animation and saves it as a game file (`.glb`).
  Then the result opens in a 3D view with a timeline and inspector. See
  "The Kinetica app" below.
- **Body-only clips from a phone.** For video with no pitch to calibrate
  against, the followed player's own motion: grounded on the floor, the
  whole body solved on the player model, planted boots held, shake smoothed,
  fingers and wrists included.
- **Game export.** glTF 2.0 with every skin joint keyed at the video's real
  timestamps and a root joint for root motion; checked joint by joint
  against the preview. Not yet tried inside Unreal or Unity.
- **Broadcast clips.** The camera is solved from the pitch markings, so
  positions come out in pitch metres, with a four-view preview.

Not solved yet: GEM-X's foot contacts drop out when the phone pans fast, so
some running steps are not planted; GEM-X's floor can drift on broadcast
footage; broadcast (pitch) clips are not smoothed or exported yet;
following players through a whole match (Milestone 3) is unverified.
[STATUS.md](STATUS.md) records the measurements and limits.

## The Kinetica app

```
kinetica [VIDEO] [--open RESULT_DIR] [--out DIR] [--fast] [--pick FRAME:X,Y]
         [--root in-place|motion] [--python PY] [--gemx-models DIR] [--quit-when-done]
```

An editor window in the style of a game engine (dark panels, a 3D view, a
timeline). Open a video from File > Open, by dropping it on the window, or
on the command line. Six steps run along the top, each with its progress
and time:

1. **Open the video.** Phone videos are turned upright (their rotation tag
   is read directly) and brought to about 30 frames a second.
2. **Find the people** (YOLOX detector, every frame).
3. **Pick the player.** Click their box (scrub the timeline for another
   frame), then **Follow this player** or Enter. `--pick FRAME:X,Y` skips
   the click.
4. **Read the body** with GEM-X (77 joints, its own rotations).
5. **Build the animation**: grounding, whole-body solve on the player
   model, planted feet, smoothing, and the game file.
6. **Check the game file**: played back and compared joint by joint.

When it finishes the window becomes the editor for the result:

- **Hierarchy** (left): the clip, camera, floor, the followed player and
  their 22 joints. Click one to inspect it.
- **Scene** (centre): the video with the followed box beside the animated
  skeleton in 3D. Left-drag orbits, right-drag pans, the wheel zooms,
  double-click resets. Planted boots get a ring. The **Player model** and
  **Video + skeleton** tabs play the rendered previews.
- **Inspector** (right): every number comes from the result's own files
  (body capture, grounding, foot planting, smoothing, export and the
  check), or a joint's position, rotation and speed.
- **Timeline** (bottom): each boot's planted frames, the frames grounding
  lowered and the keys; drag to scrub, Space plays. **Console** shows
  every stage's log.

Everything goes in `VIDEO_kinetica/` next to the video: `NAME.glb`, the
preview videos and each stage's log. Opening a video that already has a
finished folder opens that result instead of running again; `--open DIR`
opens any result folder. If a stage fails the window says which, shows
its log and stops; there is never a result without every stage
succeeding. Pipeline > Stop cancels a run.

The app runs Kinetica's own tools in turn (`kinetica_preview`, and
`tools/kinetica_gemx.py` in Python, because GEM-X is a PyTorch model). It
needs the YOLOX model in `models/` and GEM-X's Python environment and
models (`--python`, `--gemx-models`, or `KINETICA_PYTHON`). On a CPU, GEM-X
takes most of the time: about 8 minutes for 4 seconds of video in our test
container, or about 3½ with `--fast` (below). On a Mac, the installer
below sets all of this up; Windows has no installer yet.

**Faster GEM-X.** Run `tools/export_gemx_onnx.py` once (see "3D body with
GEM-X"). After that the app runs GEM-X on ONNX Runtime by itself, with the
same result as PyTorch. `--fast` uses the 8-bit copies: about twice as fast
on a CPU, with the body pose a few millimetres different (worst moments up
to 16 cm, in mid-air frames). Use it for drafts. ONNX Runtime also uses
Apple's CoreML or Windows' DirectML when they are there, but that is not
measured yet.

**Building the app.** It is on by default (`-DHM_BUILD_APP=ON`, target
`kinetica_app`, file `kinetica`). Besides Kinetica's own needs it uses
OpenGL 3 (every Mac, Windows and Linux desktop has it; on Linux install
the GL headers, e.g. `libgl-dev`), GLFW (the system copy if found,
otherwise CMake downloads 3.4) and Dear ImGui 1.91.8 (downloaded by CMake).
The fonts are in `assets/fonts/`. Licences: Dear ImGui MIT, GLFW zlib,
Inter and JetBrains Mono SIL Open Font Licence 1.1 (texts beside the
fonts); all fine to ship in a commercial product. Help > About lists them.

## Install on a Mac

`installers/mac/` is a one-step installer, made for an Intel Mac (tested
target: Mac mini 2018, macOS 15). Download that folder, or paste this into
Terminal:

```
bash -c "$(curl -fsSL https://raw.githubusercontent.com/mk017-hk/Kinetica-Engine/claude/m4-native-motion/installers/mac/install.command)"
```

It checks for Apple's Command Line Tools, then everything goes into
`~/Kinetica`:
- the source, from this repository;
- Miniforge with one conda-forge environment (`environment.yml`: PyTorch
  2.10 with MKL, OpenCV 4 without its GUI, LGPL FFmpeg, clang; plus
  `requirements.txt` for GEM-X's Python packages);
- the build of the app;
- the YOLOX and GEM-X models;
- GEM-X's ONNX copies (skip with `--no-fast`).

It then makes `~/Applications/Kinetica.app`. Run it again to update. It
needs about 30 GB of disk, about 10 GB of downloads and no account.
`uninstall.command` removes it. `READ ME FIRST.txt` is the same in plain
steps.

Why conda-forge: PyPI stopped publishing PyTorch for Intel Macs at 2.2,
and GEM-X needs 2.10, which conda-forge still builds for Intel. On Intel
Macs GEM-X's ONNX Runtime uses the CPU, not CoreML (no Neural Engine, and
the 8-bit layers are not CoreML operations); `KINETICA_ORT_COREML=1`
tries CoreML anyway. Apple Silicon uses the same steps without the MKL pin
and is untested.

**Apple GPU (Apple Silicon Macs).** On an M-series Mac, GEM-X's two large
image networks run on the Mac's graphics chip through PyTorch's Apple GPU
engine (called MPS); `--device auto` picks it when there is no NVIDIA card.
The app uses it for normal runs on Apple Silicon (Fast mode stays on the
8-bit ONNX networks). Anything the Apple GPU cannot do is passed to the CPU
by PyTorch (`PYTORCH_ENABLE_MPS_FALLBACK=1`, set by Kinetica). GEM-X's last,
short stage and the SOMA body model stay on the CPU: they use 64-bit
numbers, which Apple GPUs do not have, and take under a second.
`KINETICA_GEMX_BACKEND=onnx` makes the app use ONNX Runtime (CoreML)
instead, to compare. This has not run on a Mac yet. To check it on yours,
run the same clip both ways and compare:

```sh
cd ~/Kinetica/src
PY=~/Kinetica/env/bin/python
$PY tools/kinetica_gemx.py CLIP FRAMES cpu.json --seed-px F:X,Y --body-only --device cpu
$PY tools/kinetica_gemx.py CLIP FRAMES mps.json --seed-px F:X,Y --body-only --device mps
$PY tools/compare_gemx_runs.py cpu.json mps.json --max-median-mm 2
```

CLIP and FRAMES are the `clip.mp4` and `people/frames.jsonl` in any result
folder the app made, and F:X,Y is the pick shown in its log.

## Build and run the preview

Use a C++20 compiler, CMake 3.20+, OpenCV with video decoding and MP4 writing,
Eigen 3.4+, nlohmann/json 3.11+ and the ONNX Runtime C++ distribution for your
architecture. Its root should contain `include/onnxruntime_cxx_api.h` and
`lib/`. This run used GCC 14, OpenCV 4.10 and ONNX Runtime 1.20.1 on Linux
x86-64 CPU. CMake can fetch missing build dependencies. Check that it prints
`ONNX Runtime found`. The preview refuses to run without it.

Run these commands from the repository root. Replace the runtime path and
supply a clip you have the right to use. The example range is specific to
the owner's [registered match](FOOTAGE.md).

```sh
cmake -S kinetica -B build -DCMAKE_BUILD_TYPE=Release -DHM_BUILD_TESTS=ON -DHM_BUILD_TOOLS=ON -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build --config Release --parallel 2
python3 tools/download_models.py
python3 tools/download_models.py --verify
./build/bin/hm_tests
./build/bin/kinetica_preview match.mp4 milestone4_evidence/play --start 96004 --frames 100
python3 tools/check_preview.py milestone4_evidence/play
```

On Windows with Visual Studio use `build\bin\Release\kinetica_preview.exe`
and the same directory for `hm_tests.exe`. Put the ONNX Runtime DLL on PATH
or beside the executables. On Apple Silicon use native arm64 dependencies.
The session tries CoreML when ONNX Runtime reports that provider, with CPU
available for the same weights. Both target operating systems still need
on-device testing. A GPU is optional.

- The default download provides YOLOX-s at 640 px and MoveNet SinglePose
  Thunder at 256 px. Use that profile for the preview. For another directory
  pass `--output-dir DIR` to the downloader and `--models DIR` to the tool.
  See [MODELS.md](MODELS.md) for training data, licences and SHA-256 digests.
- Use a new output directory. Frame indices start at zero. Omit `--start`
  for the beginning or `--frames` to read to the end. Use a constant-rate
  source. The preview preserves its frame rate and contains no audio.
- `preview.mp4` is the four-view render. The highlighted local track appears
  in amber. Pass `--focus 3` to request a specific local ID. The default
  keeps a subject while measured and can change when that subject is lost.
- `frames.jsonl` records each source frame, time, cut flag, calibration,
  mapping, camera, local IDs, ground positions, speeds and COCO-17 joints
  in metres with confidence. Joint entries below 0.30 and unavailable
  speeds are null. Use the segment and local ID together. A rejected
  calibration has an empty player list and a reason. Every frame also
  records every person box the detector found (`people_px`), the decoder's
  timestamp (`pts_ms`) and a small greyscale thumbnail (`fingerprint`), and
  a calibrated frame records the camera's rotation (`camera.world_to_camera`).
  The GEM-X stage below uses these to follow one player and to prove it
  decoded the same frames.
- The checker uses Python with OpenCV. It decodes the entire output, checks
  timing and continuity and checks that a reliable ankle is on the grass.
  A run with no reliable poses returns an error and retains the refusal log.

## Camera and pose measurements

The pitch is 105 × 68 m, centred on the middle spot. X runs along its length,
Y across its width and Z up. A fresh solve matches straight lines to the
pitch or uses the halfway line and centre circle. Each following frame must
pass the marking checks. A cut resets the camera, IDs and speeds. A
rejected estimate clears IDs and speeds immediately.

### Stage C1 • Fit movement to a player

Use a private, authorised character in metres with Y up and +Z forward.
The automatic rigging tool expects a centred, upright player with arms at
the sides, an uncompressed GLB and no existing skin. If the GLB already
has Kinetica's 22 named joints and bind pose, skip the first command.
The tool straightens the spine, ties clothing to an arm or leg only where
it wraps round it, and blurs weights along the surface so coarse clothing
does not tear (STATUS.md has the measurements). Re-run it after updating
the tool; older rigged files keep their old weights.

```sh
python3 tools/rig_player_model.py ../private/player.glb ../private/rigged.glb
build/bin/kinetica_preview VIDEO NEW_OUTPUT --motion MOTION_JSON --player-model ../private/rigged.glb
python3 tools/check_preview.py NEW_OUTPUT
build/bin/hm_tests --gtest_filter='PlayerModel.*'
python3 -m unittest tools/test_rig_player_model.py
```

Use `--camera lines` for older motion recorded with that camera solver.
Only the player panel changes. The skeleton and motion log retain the
source estimates. The character follows the source pelvis and limb
directions, keeping the original distances from parent to child. If a
limb is longer or shorter, the rendered wrist or boot may miss the
source target. The solver estimates how much to twist each limb.
A short correction pass reduces severe local edge deformation after skinning.
It affects the displayed surface only. There is no contact lock. A partial 2D lift can also drive this panel,
with unseen bones hidden. Unrelated rigs with other names, axes or
hierarchies still need conversion. The private test player is excluded
from the commercial build. This command does not add a ball to the
four-view renderer. The separate No. 42 comparison uses the assisted
ball fit documented in STATUS.md.

### Stage B camera checks

The preview defaults to `--camera grass`. This needs the OpenCV video module.
After the first valid line solve it tries to align the physical camera to
the paint before fixing the tripod centre. It follows grass patches in
both directions to estimate pan, tilt, roll and zoom. Each accepted frame
must still pass the same pitch checks. After a refusal a prediction can
seed the next solve for up to eight rejected frames. It is never published
as a camera. A fresh solve is required after the gap expires. Where texture
is insufficient, the existing line search remains available.

`camera_source` in frames.jsonl is direct, grass_tracked, line_tracked or
refused. Grass flow records the number of agreeing patches, mean inlier
error in pixels and gap length. These describe tracking support. They
cannot prove absolute camera accuracy. The older `--camera lines` mode
remains available for playback of saved motion from the earlier solver.
When reusing a log, its recorded cameras take precedence. Recompute GEM-X
for a changed camera. Never silently replace the cameras inside motion.json.

To repeat the private comparison on the registered No. 42 extract, run

```sh
P=../private-42
O=../out/stage-b
for mode in lines grass; do
  build/bin/kinetica_preview "$P/no42-source.mp4" "$O/$mode" --camera "$mode" --start 113 --frames 134 --workers 2
  python3 tools/check_preview.py "$O/$mode"
done
python3 tools/compare_cameras.py "$P/no42-source.mp4" "$O/lines/frames.jsonl" "$O/grass/frames.jsonl" "$O/paired.json"
python3 tools/review_camera.py "$P/no42-source.mp4" "$O/lines/frames.jsonl" "$O/grass/frames.jsonl" "$O/paired.json" "$O/review.mp4" --motion "$P/motion.json" --track "$P/reference/track.json"
python3 tools/check_foot_slide.py "$P/no42-source.mp4" "$O/grass/frames.jsonl" "$P/motion.json"
python3 tools/check_foot_slide.py "$P/no42-source.mp4" "$O/grass/frames.jsonl" "$P/motion.json" --use-preview-cameras
```

The camera comparison checks the two decoded image sequences and uses a
separate grid of turf templates at whole-pixel precision. It reports the
median displacement error per frame pair. The foot comparison holds the
original 2D foot pixels and contact pairs fixed, then compares each camera
against local dense flow. Both are image checks. Neither measures 3D
sliding after new motion inference.

GroundLifter intersects each joint ray with a vertical plane facing the
camera through the measured ground contact. That gives pitch position and
height estimates. Movement toward the camera within the body is unknown.
The joint span is the vertical distance between accepted joints. The lower
ankle is grounded independently each frame. This does not establish a
slip-free planted foot across frames. The pitch ends can be exchanged by
a half turn. There is no team or persistent identity assignment.

For the 1.2-second cut example, use `--start 3902 --frames 30`. To inspect the
single-image solver without models, run `./build/bin/kinetica_pitch frame.png
--calibrate --out milestone4_evidence/lines`. For the paired comparison, build
the original `kinetica_pitch` at `a64371b` in a separate checkout. Supply the
two binaries in that order to the benchmark. Sampling requires a recent
Python OpenCV with FFmpeg and CAP_PROP_N_THREADS.

```sh
python3 tools/benchmark_pitch.py match.mp4 /path/to/original/kinetica_pitch ./build/bin/kinetica_pitch milestone4_evidence/paired
```

Only use private output directories for footage and derived review images.
Do not commit footage, weights or raw measurements.

## 3D body with GEM-X (one player, work in progress)

GroundLifter above flattens each body onto a plane facing the camera, so it
cannot see a knee coming towards the lens. NVIDIA GEM-X can: it estimates a
full 3D body (77 joints, toes included) from a single camera. Kinetica uses it
for one followed player at a time, in three steps:

1. `kinetica_preview` measures the camera and finds every person (above).
2. `tools/kinetica_gemx.py` (Python) follows one player from a frame and ID
   you choose, and gives GEM-X Kinetica's own boxes, focal length, camera
   rotations and the real 25 fps timing. It writes `motion.json`: the body in
   the camera's coordinates on every frame, plus GEM-X's planted-foot flags.
3. `kinetica_preview --motion motion.json` puts that body on the pitch and
   draws it in all four views. Only frames with a calibrated camera are
   placed. One body size is chosen for the whole clip so that planted feet
   rest on the grass; on each frame with a planted foot, the distance from
   the camera is corrected the same way, and in between the correction is
   interpolated.

GEM-X needs its own Python environment and about 7 GB of weights. Read the
licence note in [MODELS.md](MODELS.md) first: one question is still open.

```sh
python3 -m venv .venv-gemx
.venv-gemx/bin/pip install -r tools/gemx_requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python3 tools/download_models.py --profile gemx
python3 tools/download_models.py --profile gemx --verify
./build/bin/kinetica_preview match.mp4 out/frames --start 91513 --frames 134
.venv-gemx/bin/python tools/kinetica_gemx.py match.mp4 out/frames/frames.jsonl out/motion.json --seed 91563:4
./build/bin/kinetica_preview match.mp4 out/body --motion out/motion.json
python3 -m unittest tools/test_kinetica_gemx.py
```

`--seed 91563:4` means "the player shown as P4 at frame 91563". Use
`--seed-px FRAME:X,Y` to pick by pixel instead. The stage refuses, with a
reason, when a model file is missing, when it cannot follow the player
without guessing, when the camera is unknown for longer than
`--max-camera-gap` frames, or when its decoder does not return exactly the
frames the preview saw. The last command runs the stage's tests; they need
only numpy. [STATUS.md](STATUS.md) has the first result and its limits.

**ONNX backbones (faster).** Almost all of GEM-X's time goes into two large
image networks. `tools/export_gemx_onnx.py` turns those two into ONNX files
(about 7 GB, plus 3 GB of 8-bit copies). It checks them against PyTorch and
writes `models/gemx/onnx/manifest.json`. These are made from the GEM-X
weights, so they stay out of Git and carry GEM-X's licence notes.

```sh
.venv-gemx/bin/pip install onnx onnxruntime onnxscript
.venv-gemx/bin/python tools/export_gemx_onnx.py --models models/gemx      # ran with 15 GB RAM here
.venv-gemx/bin/python tools/kinetica_gemx.py ... --backend onnx           # same result as PyTorch
.venv-gemx/bin/python tools/kinetica_gemx.py ... --backend onnx --onnx-precision int8   # about 2x faster on a CPU
```

The stage refuses ONNX files that were made from other GEM-X weights (the
manifest records each source checkpoint's SHA-256). It picks CUDA, CoreML,
DirectML or the CPU, in that order, from what ONNX Runtime offers.

## Fast preview and RTX setup

For a new build use the Release instructions above. For NVIDIA acceleration
point `ONNXRUNTIME_ROOT` at the **GPU C++ distribution** in a fresh build
directory. Make its provider libraries and the matching CUDA and cuDNN
libraries visible to the executable (PATH on Windows, LD_LIBRARY_PATH on Linux).
A CUDA compiler is optional for these sessions. Check that the runtime and
driver support the card, including Blackwell for an RTX PRO 6000 Blackwell.
The C++ preview logs each provider. ONNX Runtime may assign individual
operators to the CPU even in a CUDA session.

For a compatible CUDA 12.8 machine use these commands from the repo root
with an activated, fresh Python environment and Git. Read [MODELS.md](MODELS.md)
before fetching the registered models. Keep the source video, features and
output private. The example assumes the original full match at 1920×1080.

```sh
python -m pip install "torch==2.10.*" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r tools/gemx_requirements.txt
python -c "from tools.fast_preview import check_cuda; print(check_cuda())"
python tools/download_models.py
python tools/download_models.py --verify
python tools/download_models.py --profile gemx
python tools/download_models.py --profile gemx --verify
python tools/fast_preview.py match.mp4 out/run1 --preview build/bin/kinetica_preview --start 91513 --frames 134 --seed-px 91563:493,548 --workers 8 --feature-cache out/features
```

Use `--preview build/bin/Release/kinetica_preview.exe` for Visual Studio.
The pixel selects the same box as P4 on the reference frame. Local IDs may
change across builds. Verify the overlay before judging the motion.
The launcher checks a PyTorch GPU calculation and requires the CUDA provider
for both new ONNX sessions. The first pass only measures. GEM-X runs on the
followed range between calibrated frames. The final pass checks the saved
frames against the video, renders once, and checks frame counts, coverage
and the 22 placed joints. See `out/run1/result/preview.mp4` and
`out/run1/timing.json`. A failed run only records completed stages.

- For CPU-only testing use the CPU dependencies above with `--device cpu`.
  This selects CPU for GEM-X. The C++ engine still selects available providers.
- With at least 64 GiB of free VRAM, the default GEM-X batch is 32 frames.
  Otherwise it is 4. The rental test used both 32 and 16. The second run with 16 finished sooner. Compare `--batch-size 16`
  and `--batch-size 32` on the same GPU with separate empty caches. The
  default decoded RGB budget is 1024 MiB. Use `--frame-cache-mb 0` to stream.
- For a shorter check add `--first 91563 --last 91578`. For a second run use
  a fresh output path and add `--measurements out/run1/measurements/frames.jsonl`
  for the same start and frame count. Keep the same feature cache to reuse
  compatible neural network results. The cache key includes the RGB frames,
  crops, model weights, device type, batch size and model configuration,
  plus camera intrinsics for body features. Clear it after changing GEM-X code.
- To redraw without any inference, pass `--reuse out/run1/measurements/frames.jsonl`
  and `--motion out/run1/motion.json` to `kinetica_preview` with the same
  source, start, frame count and a fresh output directory. The log must be
  from a recent first pass. Frame numbers, timestamps, dimensions, frame rate
  and thumbnail fingerprints must agree. Use `--video off` to measure only.
- For a strict regression check on the same decoder, encoder and machine,
  run `python tools/compare_previews.py OLD_DIR NEW_DIR`. It compares every
  original measurement and the video file hash. See [STATUS.md](STATUS.md)
  for the CPU results and the limits of this test.

## Hands and wrists in native replay

Use an existing native77 recording with its original video and saved image points.
Keep inputs and outputs outside the checkout.

```bash
./build/bin/kinetica_preview "$VIDEO" "$OUT" --motion "$MOTION" \
  --player-model assets/player_model/player_rigged.glb --pose native \
  --solve on --mesh-views on
python3 tools/check_preview.py "$OUT" --motion "$MOTION" --native
python3 tools/check_hands.py "$OUT" --motion "$MOTION"
```

For pitch recordings also supply the model directory and original camera settings.
Body-only replay writes `hand_views.mp4` with independently centred video,
3D and wrist views. Use the logged projections for pixel comparisons.
Pitch mesh views contain placed frames only.

Each hand reads **tracked** when the saved picture points support a fit and
**estimated** otherwise. Corrections fade across consecutive frames. A tracked
hand can still have hidden or misplaced fingers. Use `--hand-image off` for the
bounded native pose alone. In `frames.jsonl`, inspect `hands` (under `motion`
on the pitch) for confidence counts, angles, blend, timing and projections.
The finger rig is confined to preview. The 22-joint core and exports are unchanged.

## Preserve and inspect the 77-joint motion

With `--motion`, the preview also writes `motion_record.json`. To produce that
record from a saved motion file alone, use a new output path and run

```sh
./build/bin/kinetica_preview --place-only out/run1/motion.json out/placement.json
```

This uses the supplied cameras and the same C++ pitch solver as the preview.
It does not decode footage or verify which video supplied the measurements.
The record embeds the original body_motion/1 document under `source`. In
`frames`, each calibrated placement contains all pitch positions in metres
and the change in image position in pixels from the model's projection,
in source joint order. Interpolated cameras get a null placement. The
solver still needs a calibrated frame with foot contact. The original
22-joint preview and its per-frame log stay available.

New GEM-X outputs also store decoder timestamps in ms, parent indices
(Hips has parent −1), 2D pixel observations with detector scores and
`soma_incam` model parameters. The latter retain the global camera
orientation and 76 joint rotations as axis-angle vectors in radians,
translation, identity coefficients and scale parameters. These are model
estimates. Contact probabilities describe stillness. A detector score
does not establish 3D accuracy. Older inputs remain readable with missing
channels left unavailable. Display rotations are still derived from XYZ.

## Red footballer and ball

Use the Python environment from the GEM-X instructions. This optional
Milestone 4 review tool uses NumPy, SciPy and OpenCV. It reads the authored
red footballer from commit 801ddcf. No Unreal project is required.

```sh
python tools/fit_player.py out/placement.json out/red --video match.mp4 --ball ball-labels.json
python tools/check_rig.py out/placement.json out/red
python tools/review_motion.py match.mp4 out/placement.json out/red/track.json out/review.mp4
```

A motion record supplies the exact placement scale automatically. The
reader checks every pitch transform and projection shift. Legacy motion.json
inputs still support an explicit `--scale` or default to the model size.
The review shows projected source joints beside the footage, with the
fitted ball ring and image match cross. Uncalibrated frames show only
the camera-space joint estimates. Track data includes each local root,
original hand seeds and ball positions before and after correction.
Use the exact source video for that motion file. Matching dimensions
and frame rate alone cannot establish clip identity. Omit both optional
inputs for a player-only, hips-centred animation.

- `Red.glb` is the reusable skinned A-pose. `Play.glb` includes local
  joint translations and rotations at the video's frame rate. Import both
  types of channel to preserve joint positions. The ball is a separate
  scene node with a 0.11 m radius. `track.json` keeps the source pixel
  measurements and fitted local ball coordinates. Keep these files private.
- Use a JSON file with a `labels` array of [frame, x, y] ball centres in
  full-resolution 1920×1080 video pixels. Include the first and last
  motion frames, plus labels near changes of direction. Frame numbers
  are zero-based in the supplied file. The current circular template
  expects a ball about 16 pixels wide. Inspect the observations.
- Optional `touch_frames` lists visually selected ground contacts.
  For the final pass set `kick_frame` and `assumed_vertical_m_s`. Flight
  follows a gravity estimate from this initial vertical speed. Rolling spin
  is inferred from travel and last spin continues through flight.
- The stage uses local optical flow under the player. It places the lowest
  boot on the floor on each frame and cannot represent both feet airborne.
  The continuous preview includes interpolated camera inputs. Its local
  path is unsuitable for measuring absolute pitch positions. The tool
  supports one short shot with a visible ball. It does not automatically
  recover possession, detect contacts or handle cuts and occlusion.

## Architecture

The diagram below describes the intended full pipeline. The working
preview ends at calibrated positions and poses. Downstream modules have
separate tests and blockers listed in [STATUS.md](STATUS.md).

```
Video Input ──► Player Detection (YOLOX) ───► Pose Estimation (MoveNet)
                                                      │
                                               Pose Tracking (Hungarian)
                                                      │
                                               2D→3D Lifting
                                                      │
                                        Multi-Player Tracking (ReID)
                                                      │
                                         Skeleton Mapping (22-joint)
                                                      │
                                        Signal Processing (5-stage)
                                                      │
                                     Canonical Motion Builder
                                   (limb stabilisation, root extraction)
                                                      │
                                       Motion Segmentation (TCN)
                                                      │
                                ┌───────────┬─────────┴──────────┐
                          Foot Contact   Trajectory         Motion
                          Detection      Extraction      Fingerprinting
                                └───────────┴─────────┬──────────┘
                                                      │
                                          Clip Extraction + QA Filter
                                                      │
                                           Motion Clustering (k-means)
                                                      │
                                  ┌───────────────────┴───────────────────┐
                             BVH Export                            JSON Export
                                  └───────────────────┬───────────────────┘
                                                      │
                                           Animation Database
```

### Modules

| Module | Namespace | Description |
|--------|-----------|-------------|
| Core | `hm::` | Types, MathUtils (FK/IK, 6D rotations), Logger, Config I/O |
| Pose Estimation | `hm::pose::` | Player detection, single-person pose, batch processor, depth lifting |
| Pitch | `hm::pitch::` | Camera correspondences, shot cuts, metre-scale ground contacts and lifts |
| Multi-Player Tracking | `hm::tracking::` | Persistent player IDs across frames, ReID-based re-identification |
| Skeleton Mapping | `hm::skeleton::` | COCO→22-joint mapping, rotation solver, retargeting |
| Signal Processing | `hm::signal::` | Outlier, Savitzky-Golay, Butterworth, quaternion smoothing, foot contact |
| Canonical Motion | `hm::motion::` | Limb length stabilisation, root orientation solve, local-space conversion |
| Motion Segmentation | `hm::segmenter::` | Feature extraction, temporal classification, segment merging |
| Motion Analysis | `hm::motion::` | Foot contact detection, trajectory extraction and prediction |
| Motion Fingerprinting | `hm::analysis::` | Feature vectors per clip (velocity, stride, joint stats, duration) |
| Motion Intelligence | `hm::analysis::` | Motion embeddings (128D), similarity search, interpolation |
| Motion Clustering | `hm::dataset::` | K-means clustering of clips by motion features |
| Dataset | `hm::dataset::` | Clip extraction, quality filter, classification, animation database |
| ML Generation | `hm::ml::` | Diffusion-based motion synthesis (offline, requires trained models) |
| Player Style | `hm::style::` | Style fingerprinting and library (requires trained models) |
| Export | `hm::xport::` | BVH, JSON, clip utilities (sub-clip, resample, mirror, concatenate) |
| Streaming | `hm::streaming::` | Async pipeline: concurrent decode, inference, analysis threads |

## Other tools

- `kinetica_overlay` provides the original 2D-only view. Supply
  `--detector models/yolox_s_coco.onnx --pose models/movenet_thunder.onnx`.
- `hm_demo` is a synthetic pipeline test. It does not process footage.
- `kinetica_analyse_match` needs a depth model that is unavailable.
  Its export path has yet to be verified with real lifted players.

## Module notes

### Pose Estimator (`hm::pose::PoseEstimator`)

Unified stateless pose estimator that wraps detection, 2D pose, and 3D lifting into a single `estimateFrame()` call. Suitable for use inside batch or streaming pipelines where tracking is handled externally.

### Pose Batch Processor (`hm::pose::PoseBatchProcessor`)

Accumulates video frames into GPU-friendly batches (default 8 frames). Detection runs per-frame; person crops are batched for efficient 2D pose estimation. Provides `processVideo()` for end-to-end batch processing or `addFrame()`/`flush()` for streaming integration.

### Canonical Motion Builder (`hm::motion::CanonicalMotionBuilder`)

Converts raw skeleton sequences into a canonical representation:

- **Limb length stabilisation** — measures per-joint limb lengths via median, then applies EMA smoothing to eliminate jitter
- **Root orientation solving** — derives root facing direction from hip-to-spine and left-hip-to-right-hip vectors
- **Local-space conversion** — transforms world-space joint positions into parent-relative local rotations
- **Root motion extraction** — separates root position and rotation from joint animation, enabling root motion curves

This canonical form is the standard motion format consumed by segmentation, fingerprinting, export, and ML training.

### Motion Fingerprinting (`hm::analysis::MotionFingerprint`)

Computes an 18D feature vector for each animation clip:

- **Locomotion**: average velocity, peak velocity, average acceleration
- **Turning**: average turn rate, peak turn rate
- **Stride**: stride length (from foot separation peaks), stride frequency
- **Joint statistics**: knee bend, hip rotation, arm swing, spine flexion, head stability
- **Temporal**: clip duration, frame count
- **Foot contacts**: left/right contact ratios

Includes `findSimilar()` for Euclidean nearest-neighbour search over fingerprint databases.

### Streaming Pipeline (`hm::streaming::StreamingPipeline`)

Three-stage asynchronous pipeline:

```
Decode Thread ──► [Frame Queue] ──► Inference Thread ──► [Pose Queue]
    ──► Analysis Thread ──► [Clip Output]
```

- Thread-safe bounded queues with back-pressure
- Optional frame dropping when queues are full
- Clips delivered via callback as they complete
- Real-time statistics monitoring

**Important**: Streaming mode produces per-player clips with skeleton mapping, signal processing, and segmentation. It does **not** currently run clip extraction, quality filtering, motion classification, clustering, or database export. Use standard (non-streaming) mode for the full pipeline with structured output.

### Motion Analysis Systems

#### Foot Contact Detection (`hm::motion::FootContactDetector`)

Detects per-frame foot plant events using three signals:

1. **Foot velocity** — finite difference, threshold 2 cm/s
2. **Foot height** — relative to ground plane, threshold 5 cm
3. **Temporal stability** — sliding window (3 frames) for noise elimination

#### Trajectory Extraction (`hm::motion::TrajectoryExtractor`)

Per-frame root motion trajectory with predicted future positions at t+0.5s, t+1.0s, t+1.5s using constant-velocity extrapolation with turn rate.

#### Motion Clustering (`hm::dataset::MotionClusterer`)

K-means clustering by velocity, turn rate, stride frequency, joint angles, and vertical range. K-means++ initialization with feature normalisation.

#### Motion Embeddings (`hm::analysis::MotionEmbedder`)

128D L2-normalized embeddings via Temporal CNN encoder, with feature-based fallback when no model is available.

## Project Structure

```
kinetica/
├── CMakeLists.txt          # Build configuration
├── include/Kinetica/
│   ├── core/               # Types, MathUtils, Logger, Config
│   ├── pitch/              # Pitch geometry, calibration, shot cuts, GroundLifter, GEM-X body placement
│   ├── pose/               # PoseEstimator, PoseBatchProcessor, detection, tracking
│   ├── tracking/           # MultiPlayerTracker, PlayerIDManager
│   ├── skeleton/           # SkeletonMapper, RotationSolver, Retargeter
│   ├── signal/             # 5-stage signal processing pipeline
│   ├── motion/             # CanonicalMotionBuilder, FootContact, Trajectory
│   ├── segmenter/          # MotionSegmenter, FeatureExtractor, TemporalConvNet
│   ├── analysis/           # MotionFingerprint, MotionEmbedder, Search, Interpolator
│   ├── dataset/            # ClipExtractor, AnimationDatabase, MotionClusterer
│   ├── ml/                 # DiffusionModel, MotionGenerator, OnnxInference
│   ├── style/              # StyleEncoder, StyleLibrary
│   ├── export/             # BVHExporter, JSONExporter, AnimClipUtils
│   └── streaming/          # StreamingPipeline (async decode/infer/analyse)
├── src/                    # Implementations matching include/
├── tests/                  # GoogleTest suite
├── tools/                  # CLI executables
│   ├── kinetica_preview    # Four-view measurement video and JSONL
│   ├── kinetica_pitch      # Single-frame camera diagnostics
│   ├── hm_extract          # Video → animation clips
│   ├── hm_demo             # Synthetic demo (no models needed)
│   ├── hm_batch            # Batch process multiple videos
│   ├── hm_config           # Config management
│   ├── hm_train            # ML model training
│   ├── hm_style            # Style encoder training
│   └── kinetica_analyse_match  # Full match analysis
├── training/               # Python ML training scripts (PyTorch → ONNX)
└── gui/                    # Studio GUI (Dear ImGui, optional)
```

## Why Canonical Motion Is the Source of Truth

Every downstream module — segmentation, fingerprinting, dataset export, ML training, BVH output — consumes **canonical motion clips** rather than raw pose data. This design decision has several benefits:

1. **Consistent skeleton**: All clips share the same 22-joint hierarchy with stabilised limb lengths, regardless of player body proportions in the video
2. **Root motion separation**: Root position and orientation are stored independently from local joint rotations, enabling root motion curves for game engines
3. **Noise isolation**: Limb length jitter, joint confidence dropouts, and tracking noise are filtered before data enters any analysis module
4. **Retargeting-ready**: Local-space joint rotations transfer directly to any target skeleton that shares the same hierarchy
5. **Reproducibility**: The canonical form is deterministic given the same input, making dataset versioning and comparison straightforward

The `CanonicalMotionBuilder` sits at the centre of the pipeline: tracked pose sequences enter, and all subsequent processing (segmentation, quality filtering, fingerprinting, export) operates exclusively on the canonical representation.

## Licence

MIT — see [LICENCE](LICENCE)

### Body-only player replay

For a continuous shot with no pitch solution, add `--body-only` to
`tools/kinetica_gemx.py` with the usual preview measurements and seed.
Optionally pass `--focal-px`. The default is the image diagonal. Play
the resulting JSON with `kinetica_preview VIDEO OUT --motion BODY.json
--player-model PLAYER.glb`. Check it with
`python3 tools/check_preview.py OUT --motion BODY.json`.
The full followed interval plays back. The horizontal origin follows the
hips. Gravity is estimated. The floor under each frame comes from the
soles GEM-X marks as planted, interpolated between planted frames and
never above the lowest sole (a clip with no planted foot falls back to
the tenth percentile of lowest sole height). Camera motion can bias both. The body-only panels
follow the hips in all three axes and omit the ground plane. The overhead
panel is a view of the pose, with no pitch location. The separate camera-space
observations remain available. This mode cannot report pitch speed, locate
the ball in 3D or drive calibrated pitch placement.

### Stage C2 character limits

Use `--player-model PLAYER.glb --rig c2` (the default with a rig) or
`--rig c1` for the original fixed-length transfer. Both use the same
source motion. For the followed player, `frames.jsonl` includes the rig
mode and `rig_local_m`, in model playback order, relative to the same
ground point as the displayed skeleton. In calibrated mode these fields
are inside `motion`. The original 77 joints remain unchanged.
`tools/check_preview.py` checks link lengths and C2 elbow and knee angles
when those fields are present. C2 adjusts the C++ rigged preview only.

### Private offline joint gap experiment

Use Python with NumPy, OpenCV, ONNX Runtime and PyTorch. Work outside
version control for inputs and outputs. The reviewed crop and split
manifests are private. Their formats are in the two scripts.

```sh
python3 tools/collect_joint_windows.py "$PRIVATE/videos" "$PRIVATE/samples.json" "$PRIVATE/obs"
# Check every crop sheet for the correct player and cut boundaries.
python3 tools/train_joint_gaps.py "$PRIVATE/obs" "$PRIVATE/selection.json" "$PRIVATE/fit"
python3 -m unittest tools/test_joint_gaps.py
```

The checkpoint predicts five missing 2D samples of a single elbow,
wrist, knee or ankle. It needs two visible samples on either side,
a visible parent and the same camera shot. It runs offline. For
`predict(window, joint, weights)`, pass an 11 × 12 × 3 array in
MoveNet order starting at the shoulders, with x and y in source pixels
and confidence last. Samples 3 through 7 of the target are ignored.
The return value is five estimated positions or None if context is
unreliable. The preview does not load experimental weights.

### Generate a player's joint data from the original video

When a close shot has no reliable pitch markings, use the body-only
workflow. Supply a pixel near the player on one frame of the original
video. No pose file or rendered skeleton is required. Use the GEM-X
environment and registered models described above.

```sh
python3 tools/fast_preview.py "$VIDEO" "$NEW_PRIVATE_FOLDER" \
  --preview build/bin/kinetica_preview --device cpu --workers 2 \
  --start 2073 --frames 97 --seed-px 2073:840,580 \
  --body-only --player-model "$PLAYER_GLB"
```

This example selects the featured midfielder on AFC-MF-03. Use a
different frame range and seed for another shot. Omit the player model
to preview the skeleton with the built-in mannequin.

- The detector pass uses `--measure body --video off`. It accepts
  usable detections when no pitch lift exists. An empty detection pass
  or short video still fails. Ordinary pitch preview rules are unchanged.
- Kinetica follows the player, checks decoded frame timestamps and pixel
  fingerprints and generates `motion.json` from the original RGB frames.
  It preserves the 77 named camera-space and upright positions, image
  observations and scores, SOMA rotations and contact probabilities.
- The wrapper requires the whole requested motion interval. A short
  track stops before rendering. The checked replay is under `result/`.
  With a GLB, `frames.jsonl` includes the 22 C2 rig positions separately.

A moving camera can bias the estimated pose and floor. This mode gives no
calibrated pitch position, speed or jump height. The automatic character
pass does not estimate ball depth.

### Native rotations (C3)

Files written by the current `tools/kinetica_gemx.py` keep GEM-X's own
joint rotations, SOMA's rest skeleton and, for body-only shots, each
frame's levelling. Play them instead of the position-based rig input:

```sh
./build/bin/kinetica_preview VIDEO OUT --motion motion.json --player-model PLAYER.glb --pose native --mesh-views on
python3 tools/check_preview.py OUT --motion motion.json --native
python3 tools/compare_native.py OUT/frames.jsonl twist.json
.venv-gemx/bin/python tools/render_native_review.py VIDEO OUT REVIEW --turn FRAME --kick FRAME
.venv-gemx/bin/python tools/soma_reference.py motion.json reference.json
```

`--pose native` first checks that the rotations rebuild the saved joints
within 1 mm and refuses otherwise. On calibrated clips it needs
`--player-model` and also checks that the rotations, turned from camera
into pitch axes, rebuild the placed joints within 1 mm;
`check_preview.py OUT --motion motion.json --native` then rebuilds that
pitch playback from the motion file and `motion_record.json`. The
skeleton panel shows marks across the limbs that turn with each bone's
twist. With `--player-model`, the character in the 03 panel is posed by
the native rotations themselves (C4): each of its bones turns the way the
matching GEM-X bone turned, its own bone lengths are kept, and the hips
are scaled to its leg length. Add `--mesh-views on` to also write
`mesh_views.mp4`, the posed character from four sides. The character's
skin follows its joints by dual-quaternion skinning, which keeps hips,
shoulders and elbows from pinching; `--skinning linear` restores the
earlier linear blend. The [fitted test player](assets/player_model/README.md)
also uses the Kinetica surface solver in dual-quaternion mode. The rig tool
selects its measurements only for the exact supplied source GLB. Other assets
retain the general rig. Each frame logs `rig_stretch`, `rig_thickness` and
`rig_skinning`. Compare `rig_stretch_before_fit` (where present) with
`rig_stretch` for absolute fractional changes in edge length. Use
`rig_edge_ratio.min` and `rig_edge_ratio.max` for the actual shortest and
longest relative lengths. Run
`check_preview.py --native` afterwards: it also checks that the player's
bones point along GEM-X's.
`check_preview.py --native` rebuilds the playback from the motion file
and checks every logged rotation and position. `compare_native.py`
compares C2's estimated twist with native twist per bone, plus the head
about its own up axis; `soma_reference.py` checks Kinetica's decoder against SOMA itself.

**Whole-body constraints (C5).** Add `--solve on` (with `--pose native`
and `--player-model`) to nudge the whole native pose at once after it is
moved onto the player. The player's feet and toes are pulled towards
GEM-X's (scaled to the player's size), and its hands, feet and toes
towards the keypoints in the picture, while every joint stays close to
its native rotation and inside anatomical limits, and corrections change
smoothly from frame to frame (reset at cuts and gaps). Off by default;
with it off, output is unchanged. Each frame logs a `c5` record: every
cost term and limit before and after, how far each joint turned, the
pelvis shift, why the solver stopped, and per-joint errors in cm and
pixels. `check_preview.py --native` then checks the run independently.
The picture points are the keypoints GEM-X itself was fitted to, so
picture errors are self-fit, not an independent accuracy measure.
The default is `--pose positions`, the earlier behaviour.

**Planted feet (C6).** Add `--plant on` (with `--solve on`) to keep a
boot still while it is on the ground. Each foot is tracked as airborne,
landing, stance, toe pivot or release from GEM-X's contact scores and the
sole's height; a kick's swinging foot is never held. Every contact gets
one anchor under the player's own boot (heel and toe), the whole body is
shifted slightly so held boots stay on their anchors, and the whole-body
solve holds them there. Pitch clips anchor on the grass; body-only clips
keep each foot at the height it landed. Each frame logs a `c6` record and
the player panel reads "Native + planted feet (C6)". `check_preview.py
--native` checks that held boots stay within 2 cm of their anchors and
slide at most 1 cm a frame. Results are in STATUS.md "C6".

**Smoothing (C7).** Add `--smooth on` (with `--solve on`, best with
`--plant on`) to take the frame-to-frame shake out of the finished
animation. Every frame is solved first; then each bone's rotation and the
hips' path are smoothed over the whole shot
(`kinetica/src/signal/MotionSmoother.cpp`): shake faster than 6 Hz goes,
one-frame glitches are pulled back, and fast real movement such as a kick
keeps nearly all its speed at the same frame. Real timestamps are used,
and nothing is smoothed across a cut or a long gap. Smoothing on its own
nudges planted boots off their anchors, so a final foot-lock pass puts
them back, moving the legs as little as possible and trusting only the
anchors. Each frame logs a `c7` record; `check_preview.py --native`
checks it, and the planted-feet checks run on the smoothed result. Body-only
clips only for now. Results are in STATUS.md "C7".

**Grounding (body-only).** Add `--ground on` (with `--pose native
--player-model`) to keep the player on the floor. On a phone that pans
fast, GEM-X can lift a running player a metre into the air; grounding
allows only what a real jump of that length could reach and puts longer
"flights" back on the floor. It is recommended for every body-only clip and
before `--export`. Results are in STATUS.md "Grounding".

**Game export (C10).** Add `--export OUT.glb` (needs `--solve on --plant
on`; add `--ground on --smooth on` for clean motion) to write the player model with the
clip as a glTF 2.0 animation that Unreal Engine 5, Unity, Godot and Blender
import. Every skin joint, fingers included, is keyed at the video's real
timestamps; a `root` joint sits on the floor above the hips.
`--export-root in-place` (default) keeps it still; `--export-root motion`
gives it the hips' path. On a body-only clip that is only the travel the
planted feet imply. Axes are converted to glTF's (metres, Y up, facing +Z),
with the planted soles on the floor. Check a file with
`python tools/check_gltf_animation.py OUT.glb OUT_DIR --motion M`: it plays
the file back and compares every joint with the preview. Not yet tried
inside an engine. Results are in STATUS.md "C10".

**Ball and cones (body-only clips).** `tools/kinetica_ball.py` finds the
player's ball with the YOLOX-s detector ("sports ball") and white training
cones by shape and colour, and places both in 3D next to the GEM-X body:

```sh
python tools/kinetica_ball.py clip.mp4 motion.json ball.json
build/bin/kinetica_preview clip.mp4 out --motion motion.json --player-model assets/player_model/player_rigged.glb \
    --pose native --solve on --plant on --mesh-views on --ball ball.json
```

The ball is chosen frame by frame as the one nearest the player's feet
that moves smoothly; a ball the player never comes within a metre of is
someone else's and is left out. It sits on the grass unless the picture
proves it is in the air. Gaps of up to 6 frames are filled and marked
"bridged"; longer ones stay "missing" and the ball is not drawn (nothing
is invented, so a struck ball that turns into a blur simply disappears).
On the video a white ring marks the ball and a yellow triangle each cone.
In the 3D views the ball is a black-and-white football and each cone a
cone in the colour seen. A detection sitting on a cone is never taken
for the ball. Every frame logs a `ball` record. Without a pitch camera,
cone positions follow GEM-X's own camera estimate, so they can shift a
little as the player moves.
