# Kinetica Engine status

Milestone 4 is in progress. Milestones 3 and 5 remain on hold.

## Faster GEM-X: ONNX backbones (`--backend onnx`, app `--fast`)

GEM-X's two DINOv3 image backbones (about 840 million weights each) now
convert to ONNX (`tools/export_gemx_onnx.py`). GEM-X's own cropping, heads
and the rest stay in PyTorch. The ViTPose backbone computes rotary
positions in bfloat16, which ONNX Runtime cannot run. The export uses fixed
position tables and rounds the same values through bfloat16 in 32-bit
operations, giving the same numbers. It also makes an 8-bit copy of each
backbone: most layers have 8-bit weights, but the last MLP layer of each
block stays 32-bit, because 8 bits moved the pose too far (below).

Owner's shot clip, frames 0-127, CPU only (4 cores), compared with PyTorch:

| GEM-X backbones | GEM-X stage | 2D keypoints | 3D pose (hips-relative) | Hips position |
|---|---|---|---|---|
| PyTorch | 350 s | — | — | — |
| ONNX 32-bit | 314 s | median 0.0 px | median 0.1, p95 0.7, worst 3.6 mm | worst 16 mm (any joint) |
| ONNX 8-bit (kept, `int8`) | 173 s | median 0.0, p95 2.9 px | median 4.1, p95 23, worst 160 mm | worst 20 cm |
| ONNX 8-bit, every layer (rejected) | 100 s | median 1.9, p95 5.9 px | median 19, p95 90, worst 359 mm | worst 50 cm |

The worst 8-bit differences are in the mid-air frames 96-111, where
GEM-X's own height is already unreliable and grounding overrides it. The
8-bit motion still passes the rest of the pipeline: `--ground --solve
--plant --smooth --export`, the foot lock's largest move 5.0 cm, planted
boots vary 4.0 cm, and `check_gltf_animation.py` OK. 2D fit to the video:
median 5.6 px, the same as PyTorch.

App: `kinetica` uses the ONNX backbones when the manifest is there and
`--fast` picks the 8-bit ones. Real run, `--pick 0:282,599 --fast`: whole
app 278 s (GEM-X 205 s) against 590 s (GEM-X 506 s) in the earlier
recording; exit 0, game file check OK.

Honest limits: on this CPU, 32-bit ONNX is only about 10 % faster than
PyTorch. The bigger gains expected from CoreML (Mac) and DirectML or CUDA
(Windows) are not measured: none of them is in this container. 8-bit is
checked on one clip only. The ONNX files are about 7 GB at 32-bit plus
3 GB at 8-bit, all made locally and never committed.

## Kinetica app (`kinetica VIDEO`)

One program from a video to a checked game file
(`kinetica/tools/kinetica_app.cpp` plus `tools/app/`, built as `kinetica`).
Since 16 December 2026 it is an editor window in the style of a game
engine (Dear ImGui on OpenGL 3): a pipeline strip with the six stages,
hierarchy, a 3D view of the animated skeleton beside the video, an
inspector, a timeline of planted boots and grounding, and a console. Every
number in it is read from the result's own files.

Real run through the editor on a virtual screen (the owner's shot clip,
4.8 s, phone, 60 fps; `--pick 0:282,599 --fast --quit-when-done`): GEM-X
followed frames 0-127; the game file check passed (worst joint 0.0001 mm);
exit code 0. Times on this 4-thread CPU container: open 5 s, people 35 s,
GEM-X (8-bit ONNX) 6 min 29 s, animation 43 s, total 8 min 8 s. A second
run picked the player by clicking their box and pressing Enter (recorded,
then stopped during GEM-X). Opening the finished result shows the same
numbers as the logs, plays the skeleton, the player model and the video
with skeleton, and selects joints. The result reader has 5 unit tests
(`tests/test_app_result.cpp`); the suite is 524 passed, 2 skipped.

Earlier the app was an OpenCV window; the first real run with it took
open 5 s, people 34 s, GEM-X (PyTorch) 465 s, animation 36 s, check 2 s.

Found on the way: OpenCV turns phone video with a −90° rotation tag
upside down when it rotates it itself, and reports the tag with opposite
signs in different versions. The app reads the tag from the file and turns
frames itself (see "Mac installation pack"). (`kinetica_preview` and the GEM-X stage given such a file
directly would still see it upside down; the app always hands them its
own upright copy.)

Not yet: an installer (the app needs Kinetica's build, the YOLOX model and
GEM-X's Python environment); the editor has only run on Linux (virtual
screen), not yet on a Mac or Windows; GEM-X is the
slow part (no GPU here; see "Faster GEM-X" above for `--fast`).

## Mac installation pack (`installers/mac`)

One installer for an Intel Mac (the owner's Mac mini 2018, macOS 15),
documented in README "Install on a Mac". Not yet run on a Mac: no Mac is
reachable from the build machine. What was checked instead:

- **The Mac's packages resolve.** The conda-forge environment solves for
  Intel macOS 15.7 (PyTorch 2.10 MKL, OpenCV 4.12 headless, LGPL FFmpeg,
  clang 21; 560 MB). Every pip package has an Intel Mac build for Python
  3.12. The newest such versions are older than the ones used here:
  onnxruntime 1.23.2 (was 1.32), warp-lang 1.9.1 (was 1.20).
- **Those exact versions run the whole pipeline** (on Linux): exit code 0,
  game file check OK, 6 min 33 s for the shot clip.
  - Default 32-bit GEM-X on onnxruntime 1.23.2 against PyTorch: 3D
    joints 0.1 mm median, 6.6 mm worst.
  - Everything except onnxruntime matches the newer set to 0.03 mm.
- **8-bit (Fast GEM-X) rounds differently by onnxruntime version.**
  1.23.2 against 1.32 on the same 8-bit files: 3D joints 5 mm median,
  13 cm worst. Each is about equally far from PyTorch (upright joints
  7-8 mm median, 30-37 cm worst, in the mid-air frames). The 8-bit files
  that 1.23.2 makes are byte-identical to those made here.
- **The code compiles with clang and libc++**, the Mac's compiler and
  standard library. Only the file chooser is Mac-only; it was compiled
  separately.
- **The installer itself ran from start to finish on Linux**, with
  macOS's own commands faked:
  - clone or update from GitHub, Miniforge environment, pip packages;
  - build with conda's compiler, models, Kinetica.app (launcher, icon,
    Info.plist), final check;
  - then a full clip through the installed app's launcher: exit code 0,
    game file check OK, all 128 frames followed, 6 min 49 s.
  - It caught three faults, all fixed:
    - The C++ tools need ONNX Runtime; it is now conda-forge
      onnxruntime-cpp.
    - A stray ONNX Runtime in /usr/local got into the build; /usr/local
      and Homebrew are now ignored.
    - Newer OpenCV (4.12 on the Mac, 4.13 here) turned phone video
      upside down. OpenCV reports the rotation tag with opposite signs in
      different versions (4.6: 270°, 4.13: 90° for the same clip), so the
      app now reads the turn from the MP4/MOV file itself. Checked on
      test videos tagged 0, 90, 180 and 270° with both OpenCV versions:
      every one matches FFmpeg's upright picture.
  - Not exercised here: Apple's Command Line Tools, the macOS SDK, Cocoa
    windows, the CoreML skip, the file chooser and Gatekeeper.

Code changes for the Mac:
- File > Open uses macOS's own chooser.
- The video is opened through FFmpeg, because Apple's AVFoundation would
  not report a phone's rotation tag.
- On Intel Macs, ONNX Runtime uses the CPU instead of CoreML in both C++
  and Python (`KINETICA_ORT_COREML=1` overrides).
- Not measured: speed on the Mac's i7-8700B, and 8-bit accuracy on a CPU
  without VNNI (the Mac's 8-bit instructions differ from this machine's).

## Apple GPU for GEM-X (written, not yet run on a Mac)

- `tools/kinetica_gemx.py --device mps` runs GEM-X's two image networks
  (2D keypoints and body features, nearly all of its time) on an Apple
  Silicon GPU. `--device auto` now picks an NVIDIA card, then the Apple GPU,
  then the CPU. Asking for `mps` where there is none stops with a reason.
- The last stage (temporal motion, under a second) and the SOMA body model
  stay on the CPU on a Mac: GEM-X gives them 64-bit frame times, which Apple
  GPUs cannot hold.
- PyTorch's CPU fallback for missing Apple GPU operations is switched on
  (only on macOS, only if not already set).
- ONNX backbones now hand their output back on the device the rest of the
  network uses (before, a GPU run with `--backend onnx` would have mixed
  devices).
- The app uses PyTorch on the Apple GPU for normal runs on Apple Silicon,
  ONNX Runtime elsewhere, and 8-bit ONNX for Fast mode everywhere.
  `KINETICA_GEMX_BACKEND=torch|onnx` overrides.
- `tools/compare_gemx_runs.py` compares two results of the same clip
  (keypoints in pixels, joints in mm) and can fail above a limit.
- Checked here: the device choice and the app's engine choice have unit
  tests (Python: 24 in the GEM-X stage; C++: 528 passed, 2 skipped); a full CPU run on the shot
  clip with the changed script matches the earlier result exactly
  (0.00 mm on every joint, `compare_gemx_runs.py`); conda-forge's Apple Silicon PyTorch 2.10 (the one the installer
  picks) contains the Apple GPU engine.
- Not checked: any run on an Apple GPU, its speed, and how close its
  answers are to the CPU's. That needs the owner's M-series Mac and the
  three commands in README ("Apple GPU").

## Grounding (`--ground on`) and a foot-lock fix • own shot clip

A new own clip (a friend's run-up and shot, phone, 60 fps converted to 30,
4.8 s; the player in white socks followed for 4.2 s) showed two faults.

1. **GEM-X lifts a running player off the ground.** From the run-up on, the
   phone pans fast and GEM-X's height breaks: the whole body floats 0.5 to
   1.3 m above the grass for up to 0.6 s, and its foot contacts read 0 while
   he is clearly running. `--ground on` (`kinetica/src/motion/Grounding.cpp`)
   keeps a body-only player on the floor unless a real jump could lift them:
   an airborne spell of T seconds may rise only as a thrown ball would
   (g·τ(T−τ)/2, a few cm for a running stride); anything higher is moved
   down; a spell longer than 0.4 s is not believed and goes back on the
   floor (reported; a long real jump such as a diving header would be
   flattened too). The floor is the median height of the feet on frames
   GEM-X calls planted. Every frame logs `grounding.shift_m`.
2. **The foot lock after smoothing (C7) did not let go.** Once a boot lifted,
   the lock's correction faded by only 0.25 % a frame (limb stiffness 0.05
   m/rad against 1.0 for following the last frame), so a corrected leg
   stayed bent for the rest of the shot (20 cm on this clip). Joints now
   return to the smoothed pose at 0.3 m/rad against 0.5: a correction fades
   within about 8 frames.

Shot clip, `--ground on --solve on --plant on --smooth on --export`:
41 of 128 frames lowered (most 1.16 m; frames 101-119 put back on the
floor); smoothing's largest hips change 28 → 3 cm; foot lock largest move
21 → 4.5 cm; `check_preview.py --native` fails before (held toe 4.5 cm off
its anchor) and passes after; the export plays the preview within 0.0001 mm.

The five earlier clips with `--ground on`: all checks pass; the own kick's
start-up frames (GEM-X's own ramp, feet up to 95 cm high) are lowered;
walk, training run and coach side clips lower 11-24 frames by 12-28 cm.
AFC 03's floor spread (planted boots over ~28 cm) is GEM-X's floor sinking
as well as rising; grounding only lowers, so that clip is still not a clean
game clip. Tests: 6 in `tests/test_grounding.cpp`.

Limits: foot contacts during the run-up are still GEM-X's (near 0), so the
running steps there are not planted and can slide; grounding is body-only.

## C10 • Game export (`--export FILE.glb`)

The finished animation now leaves Kinetica as a game file: the player
model (`player_rigged.glb`) with the clip added as a glTF 2.0 animation.
glTF is the open Khronos format that Unreal Engine 5 (Interchange), Unity
(glTFast), Godot and Blender import. Written by Kinetica's own code
(`kinetica/src/export/GltfAnimation.cpp`): no exporter SDK, nothing to
licence.

What is in the file:
- All 54 skin joints (22 body, forearm twist, 30 finger bones) keyed every
  frame with local rotations at the video's real timestamps. Hips keep
  their translation; every other bone keeps the model's own length (checked
  on every frame: within 3e-12 mm of the file's rest offsets).
- A `root` joint inserted above the hips on the floor, for root motion.
  `--export-root in-place` (default) keeps it at the origin;
  `--export-root motion` lets it carry the hips' path over the ground. On a
  body-only clip that is only the travel the planted feet imply, not
  measured ground travel (how the phone moved is unknown). The file says so.
- Axes converted once through a tested basis: pitch (x, y, z) to glTF
  (x, z, -y), metres, Y up, then turned so the player faces +Z on the first
  frame, with the first frame's hips over the origin and planted soles on
  y = 0. The floor is the median height of every held boot point (C6).
- The basis, turn, origin, floor, floor spread and source frames are written
  in the animation's `extras`.

How it is checked:
- `tools/check_gltf_animation.py OUT.glb PREVIEW_DIR --motion M` reads the
  file with its own reader, plays it by forward kinematics at every key and
  compares every body joint with the preview's frames.jsonl.
- Khronos glTF Validator (Apache-2.0, run locally): 0 errors on every
  export. Its warnings are the same as the source model's (skinned mesh
  nodes not at the root, zero-weight joint slots); one more info because the
  old inverse-bind list is left unused.
- A small independent player (plain linear skinning from the file alone)
  renders the exported clips; they match the previews.

Ten exports (five body-only clips, both root modes), all with
`--solve on --plant on --smooth on`:

| Clip | Keys | Seconds | Worst joint vs preview | Worst turn | Root travel (motion) | Floor spread |
|------|-----:|--------:|-----------------------:|-----------:|---------------------:|-------------:|
| AFC 03 | 97 | 3.84 | 0.0001 mm | 0.03° | 1.06 m | 30.9 cm ⚠ |
| Own kick | 37 | 1.20 | 0.0001 mm | 0.03° | 0.28 m | 2.4 cm |
| Own walk | 86 | 2.83 | 0.0001 mm | 0.03° | 0.65 m | 6.5 cm ⚠ |
| Own training run | 114 | 4.52 | 0.0001 mm | 0.03° | 0.32 m | 6.7 cm ⚠ |
| Coach, side | 95 | 3.13 | 0.0001 mm | 0.03° | 0.71 m | 4.6 cm |

(The 0.03° is float32 rounding in the file.) "Floor spread" is how much
planted boots vary in height (middle 80 %). Above 5 cm the export prints a
warning: GEM-X's height drifts over the shot, so feet dip below or float
above the floor at times. On the AFC 03 broadcast clip this drift is large
(planted boots range over about 30 cm), so that export is not usable as a
game clip yet. The phone clips are within a few centimetres. The own kick
clip's first two frames keep GEM-X's own start-up (hips high, feet off the
floor); trim them in the engine or with a shorter source.

Tests: 6 in `tests/test_gltf_animation.cpp` (times and values, quaternion
signs, root joint inserted without moving the mesh, a mesh node sharing a
joint's name, bad input refused) and 3 in `tools/test_gltf_animation.py`.

Not yet proven: **playback inside a real engine.** These are file-level
checks. Import a file into UE5 or Unity and check it before relying on it.
Other limits: body-only clips only; one clip per file; engine skinning will
not reproduce the preview's kit corrections (the joints are exact); fixing
GEM-X's height drift is open work.

## C7 • Smoothing (`--smooth on`)

The finished animation used to shake more than GEM-X's own output: the
per-frame body solve and foot planting add a little frame-to-frame noise
(hips jerk about 2x GEM-X's, feet and hands 20-40 % more). C7 removes it.

How: `hm::signal::smoothRotations` / `smoothPositions`
(`kinetica/src/signal/MotionSmoother.cpp`). Each bone's world rotation and
the hips' path are fitted over the shot by balancing closeness to each
frame against changes in speed (angular or linear acceleration, from
rotation logs and real timestamps). Shake above 6 Hz is removed. A frame
far from the curve counts for much less (glitches); accelerations that
survive a first plain pass are real bursts and are penalised only in
proportion (kicks keep their speed). Long gaps and cuts split the track.
Afterwards a foot-lock pass (the C5 solver with only the C6 anchors, no
picture points, the smoothed pose as the pose to keep, the pelvis held
firmly, corrections eased in and out) puts planted boots back.

Five body-only clips, `--solve on --plant on` vs the same plus `--smooth on`
(re-measured after the foot-lock fix, see "Grounding" above):

| Clip | Joint jerk mm/frame³, median | p95 | Bone jerk °/frame³, median | Held slip after, median / worst | Fastest foot kept |
|------|---------------------------:|----:|------------------------:|-----------------------------:|------------------:|
| AFC 03 (25 fps sprint) | 142 → 94 | 362 → 275 | 6.9 → 5.1 | 0.0 / 0.3 cm | 83 %, same frame |
| Own kick | 41 → 18 | 281 → 212 | 5.1 → 2.6 | 0.0 / 0.1 cm | 96-98 %, same frame |
| Own walk | 60 → 31 | 322 → 157 | 4.0 → 1.9 | 0.0 / 0.1 cm | - |
| Own training run | 77 → 46 | 329 → 218 | 5.2 → 3.4 | 0.0 / 0.1 cm | 99 %, same frame |
| Coach, side | 56 → 23 | 205 → 110 | 4.5 → 2.5 | 0.0 / 0.2 cm | - |

- Shake drops 1.5-2.6x (median) on every clip; the kick in the own kick
  clip keeps 95-98 % of its boot speed and peaks on the same frame.
- The fast broadcast sprint loses most (16-17 % of its fastest foot
  speed): at 25 fps a sprint stride is close to the 6 Hz cutoff.
- Largest change smoothing makes to any bone: 14-22°, on fast limbs; the
  foot lock moves any joint at most 7.3 cm. Both are logged per frame.
- `check_preview.py --native` passes on all five, including the C6 held
  boot checks on the smoothed result.
- Tests: 9 in `test_motion_smoother.cpp` (shake, constant spin untouched,
  kick peak and timing, glitch, cuts and gaps, frame rates and uneven
  timing, unobserved frames, positions, bad input) and `CheckC7Tests`.
- Limits: body-only clips only (pitch clips refuse `--smooth on`); hands
  and fingers follow the smoothed arms but are not smoothed themselves;
  first and last frames have less to go on.

## Ball and cones • body-only clips (`--ball`)

`tools/kinetica_ball.py` finds the ball (YOLOX-s, COCO "sports ball",
on the whole frame and on a magnified crop round the player) and white
training cones (shape and colour, followed through camera pans), and
places them in GEM-X's upright frame. `kinetica_preview --ball` draws
them in all panels: the ball as a football, cones as cones, both shaded,
shadowed and hidden behind the body where they should be.

Trial on a coach's training clip (used with permission, kept private),
four shots joined up to just after the shot:

| Shot | Frames | Ball seen | Bridged | Missing | Cones |
|------|-------:|----------:|--------:|--------:|------:|
| 1 | 28 | 0 | 0 | 28 | 3 |
| 2 | 43 | 24 | 0 | 19 | 4 |
| side | 95 | 61 | 3 | 31 | 4 |
| behind | 75 | 7 | 0 | 68 | 3 |

- In shot 1 the only ball is about 3.3 m away and the player never
  reaches it, so it is left out (correct).
- Behind: the ball is at the boot on frames 169–173, struck at ~175,
  then a blur the detector never finds again; it is not drawn after.
- `check_preview.py --native` passes on all four runs with the ball on.
- Limits: no ball flight after a strike; cones further than 6 m or seen
  in fewer than five sampled frames are dropped; very close cones that
  touch the frame edge or a watermark can be missed; pitch (calibrated)
  clips are not supported yet.
- Tests: `tools/test_kinetica_ball.py` (11: placement, path, ownership,
  bridging, cone shape, pan tracking) and
  `PlayerModelProps.BallAndConeAreDrawnInTheirOwnColoursAndOccludeEachOther`.

## C6 • Planted feet (`--plant on`)

Each boot now knows when it is on the ground and stays there
(`kinetica/src/motion/FootPlanting.cpp`). Per foot, GEM-X's ankle and
toe contact scores and the sole's height drive five states: airborne,
landing, stance, toe pivot (heel up, toe down) and release. Hysteresis
(on at 0.6, off below 0.35) stops flicker, a sole more than 10 cm up is
never forced down, and a foot swinging at 10 m/s or more (a kick) is
let go at once. A landing is held fully from its first frame, since a
sprint's contact lasts only 3-4 frames at 25 fps; lift-off fades over 2
frames, and a lifting toe is let go as soon as it is more than 3 cm from
where it was planted. For each shot (never across cuts or gaps), a
least-squares solve places one anchor per contact (heel and toe points
under the player's own boots, read from the mesh) and a small per-frame
shift of the whole body that keeps fully held points on their anchors,
smooths the hips' sideways path while no foot is down, and leaves the
up-and-down path alone (a run bounces). The C5 solver then holds each
planted heel or toe point on its anchor. Pitch clips put anchors on the
grass; body-only clips, whose floor is only estimated, keep the height
each foot landed at, judge each foot against the lower sole of the
frame, and let the steps build the path the body travels. Opt-in; with
it off, every logged value matches C5 (one new cost entry, `contact`,
reads 0).

Measured on five clips, `--solve on` vs `--solve on --plant on`, on the
same frames. "Slide" is how far a held sole point moves sideways between
two frames, before planting (GEM-X's boot) and after:

| Clip | Frames | Held point-frames | Slide before, median / worst cm | After | Off anchor, worst cm |
|---|---|---|---|---|---|
| AFC-MF-03 (body-only, sprint) | 97 | 36 | 10.9 / 19.4 | 0.14 / 0.77 | 1.25 |
| No. 42 (pitch) | 57 placed | 29 | 9.5 / 29.4 | 0.11 / 0.41 | 0.79 |
| Own kick (body-only) | 37 | 35 | 3.7 / 13.0 | 0.07 / 0.32 | 0.71 |
| Own walk-back (body-only) | 86 | 63 | 3.9 / 12.0 | 0.05 / 0.26 | 0.60 |
| Arsenal training (body-only) | 114 | 78 | 5.7 / 15.9 | 0.07 / 0.35 | 0.74 |

No. 42's 15 stance steps (two adjacent placed frames with the same ankle
or toe contact score at least 0.5): slide 9.1 cm median, 16.6 cm worst
→ 0.1 cm, 0.3 cm. On the other clips a few such pairs still move (up to
26 cm on AFC-MF-03): there GEM-X reports contact while that sole is
still 19-35 cm above the other foot, so C6 leaves it free until it lands.

What it costs. Feet against the picture's keypoints (self-fit, as C5),
median (95th percentile) px, C5 → C6: AFC-MF-03 6.8 (15.9) → 7.3 (18.3);
No. 42 1.4 (3.1) → 1.5 (3.6); kick 9.8 (44) → 11.8 (44); walk 2.8 (19.7)
→ 3.0 (29.6); training 8.6 (28.6) → 9.2 (30.9). Whole body: unchanged
within 0.6 px median. Bones stay within 20 degrees of GEM-X's (median
1.0-2.3). The body shift is large on pitch clips (No. 42: 21 cm median,
70 cm worst) because it also cancels the camera fit's known ±0.5 m
jumps of the hips while no foot is down; on body-only clips it is the
path the steps imply (it starts at zero, since those clips have none).
Time: AFC-MF-03 22 → 24 s, No. 42 75 → 81 s.

Logged but not acted on: the centre of mass (de Leva 1996 segment
fractions) and its distance outside the planted sole points. It is
outside on every frame with a foot down, 18-24 cm median, which is what
walking and running look like (a foot lands ahead of the body); a kick's
support foot is up to 53 cm to the side. Treat it as information only.

Each frame logs a `c6` record (states, weights, reasons, anchors, soles
before and after, body shift, centre of mass). `check_preview.py
--native` checks it independently: a fully held point within 2 cm of its
anchor and sliding at most 1 cm a frame, every held point naming its
anchor, no airborne foot held. Tests: 17 C++ (`test_foot_planting.cpp`:
hysteresis and fades, high soles, toe pivot, kicks, cuts, sprint steps,
a synthetic walk whose noisy root is corrected towards the truth,
free-height anchors, bounce kept, lifting toe let go, straight paths
untouched, bad input; centre of mass), 1 BodySolver (planted heel held),
1 player model (boot sole markers on the real GLB), 4 Python.

Open: GEM-X's body-only heights jump (a sole 35 cm up one frame and on
the ground the next on AFC-MF-03), so held points can move up and down
by about 2 cm; heights proper need a floor estimate (C7/C8). Contacts
come only from GEM-X; nothing independent checks them yet.
## Hands and wrists • preview trial on codex/hands

The 54-joint player uses the existing saved ViTPose observations. No new
weights, training, procedural gestures or separate crop detector. The CPU
fit needs wrist and point confidence ≥0.55, at least 12 points, three digits
with three points each, projected hand size ≥42 px, span ≥35 px and a
nearby projected wrist. It bounds wrist bend to −65…75°, sideways movement
to −35…20° and forearm roll to ±85°. These are engineering limits.
The raw counts below use the transferred native palm relative to the
forearm before limiting, including roll. Zero final samples exceeded them.

Native replay with C5 and mesh views, compared to 3076071. Counts are
per hand on placed frames. Errors are mean original-image pixels over
accepted points on tracked hands, before and after fitting the same
observations on the **new rig**. The old model lacked finger joints.
These errors measure consistency with the input. They cannot establish
3D accuracy or successful physical contact.

| Clip | Placed / frames | Tracked / estimated | Raw outside | Pixels before → after | Fit ms per pair | Total s per video frame |
|---|---:|---:|---:|---:|---:|---:|
| Phone walk and crouch | 86/86 | 52 / 120 | 74 | 16.04 → 9.06 | 0.405 | 1.08 |
| Phone kick | 37/37 | 29 / 45 | 11 | 11.93 → 6.80 | 1.960 | 1.56 |
| Arsenal training | 114/114 | 188 / 40 | 23 | 16.24 → 9.21 | 2.618 | 1.14 |
| Arsenal 3 | 97/97 | 174 / 20 | 11 | 13.58 → 7.59 | 1.473 | 1.10 |
| No. 42 | 57/107 | 0 / 114 | 0 | unavailable | 0.039 | 2.59 |

Totals include rendering, video I/O and concurrent CPU work, excluding
motion extraction. Hand fit timing excludes drawing and skinning.
No. 42 used the original shot from a partial match download with line
calibration and one worker. Fifty frames lacked placement. The body and
pitch have existing limitations including foot sliding.

For the phone clip, the local 30 fps rebuild used CFR with a 30000 time
scale. After checking all 86 saved thumbnails (maximum grey difference 2),
only fingerprints in a private motion copy were refreshed to match the
encode. Times and poses stayed unchanged. Production checks were unchanged.

The crouch index rises, but the middle finger stays too open and lip
contact is missed. Four visual left index tip marks on frames 270, 274,
278 and 281 gave mean distances 83.8 → 45.8 px, with 63.2 px remaining
at 281. This is a small manual spot check. Close-ups can be obscured by
the kit or other limbs. No collision solver or guarantee against finger
intersections. Rest views showed continuous webbing and wrists.

All 391 placed C5 records matched exactly. Medians of the per-frame
whole-mesh stretch p95 and thickness p5 follow. These include the changed
arms. Stretch increased by up to 0.0053, so mesh parity is unresolved.

| Clip | Stretch before → after | Thickness before → after |
|---|---:|---:|
| Walk | .05374 → .05899 | .81169 → .80739 |
| Kick | .04834 → .05167 | .85684 → .85272 |
| Training | .04761 → .04737 | .86958 → .87862 |
| Arsenal 3 | .04680 → .04965 | .85836 → .86239 |
| No. 42 | .04178 → .04564 | .88040 → .87529 |

Both runs passed check_preview.py --native on each clip. The new runs
passed check_hands.py, including link lengths and wrist limits. The old
22-joint kick replay produced identical frames.jsonl, mesh_views.mp4 and
preview.mp4 bytes with both binaries. Rebuilding the fitted GLB was
byte-identical. Linux CPU tests passed (480 C++, 84 Python with the
Torch-dependent check run in the GEM-X environment). Mac and Windows
remain untested. See README for replay commands. Awaiting owner review.

## C5 • Whole-body constraints (`--solve on`)

A solver now adjusts the whole native pose on the player at once
(`kinetica/src/skeleton/BodySolver.cpp`): pelvis position plus a small
turn per joint, by damped least squares. It pulls feet and toes (firmly)
and hands, elbows, knees and head (gently) towards GEM-X's joints scaled
to the player, and the same joints towards the picture's keypoints
through GEM-X's camera. Every joint is held near its native rotation
(stiffer for pelvis, spine and collarbones), inside swing/twist limits
and knee/elbow bend limits (soft, then a stiff hard bound), and near the
previous frame's correction. Steps are clamped; worse or non-finite
steps are rejected; iterations are capped at 30. Opt-in; off is
byte-identical to before.

Measured on AFC-MF-03 native (97 frames) and No. 42 calibrated native
(57 placed frames), median over frames (95th percentile in brackets):

| | AFC-MF-03 before → after | No. 42 before → after |
|---|---|---|
| Feet to GEM-X's feet, cm | 3.3 (4.0) → 1.0 (2.6) | 3.1 (3.5) → 1.1 (2.3) |
| Toes to GEM-X's toes, cm | 3.2 (3.7) → 1.0 (2.4) | 3.0 (3.3) → 1.3 (2.2) |
| Hands to GEM-X's hands, cm | 4.1–5.0 → 2.5–2.9 | 2.9–3.8 → 1.6–2.8 |
| Hands to picture, px | 14–16 (29) → 6.4 (12–14) | 2.2–3.0 (3–5) → 1.2–1.3 (2–3) |
| Feet and toes to picture, px | 12–16 (24–37) → 5–8 (12–20) | 2.2–3.0 (5–6) → 1.2–1.4 (3–4) |
| Bone direction vs GEM-X, degrees | 0 → 1.9 median, 11.4 max | 0 → 2.0 median, 13.5 max |
| Mesh P95 stretch | 4.5 % → 4.7 % | 4.0 % → 4.2 % |
| Joint limits past the soft bound | 4 (elbow sideways) → 3, none hard | 0 → 0 |

Picture errors are against the 2D keypoints GEM-X itself was fitted to
(self-fit, not an independent check). Bone lengths are unchanged
(largest drift 0.2 micrometres). Every frame converged in at most 12
iterations with no rejected steps; the solver adds about 3 ms a frame
and no memory. Frame-to-frame turning is unchanged on AFC-MF-03; on
No. 42 the feet and toes turn up to about 1.5 degrees a frame faster at
the 95th percentile (e.g. left toe 17.9 → 19.7) and the knees 1 degree,
a small amount of added motion. No native frame on either clip broke a
knee or elbow bend limit, so the limits act only as a safety net here
(tested on synthetic backward knees). The elbow's sideways bound is
loose (45/65 degrees) because a rig's rest arm roll tilts the hinge
plane; GEM-X's elbows sit 18–33 degrees off a forward plane on most
frames. Tests: 11 C++ (`test_body_solver.cpp`: untouched when targets
are met, shorter arm, backward knee, crouch, planted feet under a lowered
pelvis, unreachable target, weak observations, picture pull, continuity
and cut reset, random poses never end worse, bad input refused) and 4
Python for the checker.

## Fitted kit review • e9effbc and 8b15e00

The original 22-joint hierarchy, face, textures and source file are preserved.
The rebuilt model has new bind centres, a raised inseam, tapered limb ends
and weights based on garment connectivity. For this GLB the C++ preview
integrates rotated rest edges with soft anchors to dual-quaternion positions.
A position-based pass limits strain and resists pinching around bones.
Measurements use those actual output vertices. The older display-only
relaxation is disabled for this path.

| Motion | Previous P95 | Rebuilt before solve | Final P95 | Peak length ratio before → final | Thickness P5 before → final |
|---|---:|---:|---:|---:|---:|
| Arsenal, 97 frames | 9.02% | 14.15% | 4.50% | 3.70 → 1.27 | 0.776 → 0.866 |
| No. 42, 57 placed frames of 107 | 7.34% | 12.08% | 4.05% | 2.23 → 1.19 | 0.797 → 0.886 |

P95 and P5 are medians of frame statistics. The two before/after columns
compare the previous rig with the fitted rig including the solver. The
uncorrected rebuild has higher strain and should only be used with the
solver. Largest per-frame P95 was 6.03% and 4.75% respectively. Minimum
edge ratios of 0.522 and 0.735 show some local compression remains. No
triangle had an edge elongated over 30% after solving in either sample.
The earlier table below reported absolute fractional changes as length
multiples. The corrected length ratios above supersede those values.

The original thigh breakthrough was absent in the four-angle checks at
2124 and 91523. This is a test of two known motions, with no collision-free
guarantee. The player is licensed only for testing. No Unreal runtime or
commercial character was produced.

## After C4 • Fixes to the limits C4 listed

The owner asked for the known limits from C4 to be fixed. Status of each:

- **Mesh stretch: roughly halved by fixing the rig tool.** After the owner
  said the stretch was still very bad, the cause was traced to the
  automatic rig, not the poses. (1) The three spine joints zig-zagged
  (bones 37°, 11° and 21° off the hips-to-neck line, against at most 5° in
  SOMA), so every frame bent the torso; they now sit on that line. (2) The
  shirt's sides and the shorts were tied to the hanging arms and hands
  because those bones were nearest; a piece now follows a limb only where
  it wraps at least 9 of 12 directions round it. (3) Clothing triangles are
  2.7 to 3.4 cm against 0.7 cm on the skin, so weights jumped across one
  edge; limbs now fade out 5 to 15 cm (along the surface) beyond where
  they are wrapped, and weights are blurred along the surface over 8 cm.
  Measured with dual-quaternion skinning (`tools/rig_player_model.py`
  defaults; per-frame P95 edge stretch, median over frames):

  | Run | P95 stretch (worst frame) | Worst edge, length ratio | Shared-skin thickness, 5th pct |
  |---|---|---|---|
  | AFC-MF-03 native, old rig | 17.9 % (24.0 %) | 4.65x | 0.865 |
  | AFC-MF-03 native, new rig | 9.0 % (11.3 %) | 3.70x | 0.776 |
  | No. 42 calibrated native, old rig | 14.1 % (17.2 %) | 3.06x | |
  | No. 42 calibrated native, new rig | 7.3 % (9.1 %) | 2.23x | |

  Triangles stretched over 30 % at AFC-MF-03 frame 2124: 7.7 % to 2.7 %.
  Cost: shared skin thins a little more at the joints (0.865 to 0.776);
  more blurring lowers stretch further but thins it more. What remains is
  on the shirt front and at the shoulders, where neighbouring points keep
  different bones within the four glTF allows. Re-cutting the four bones
  so neighbours agree was tried and did not help (P95 9.0 %, thinner). Both
  runs pass `check_preview.py --native`. Tests cover the blur (keeps sums,
  does not mix separate pieces), the limb fade, the wrap rule (a sleeve
  keeps its arm; a patch beside the arm does not) and the straight spine
  (needs `KINETICA_PLAYER_GLB`). The skin also follows its joints by
  dual-quaternion skinning (Kavan et al. 2007; `--skinning linear` keeps
  the old way); tests: dual quaternions equal linear skinning for skin on
  one joint, a half-twisted elbow keeps its thickness, and turns whose
  quaternions have opposite signs blend the short way. The rigged GLB is
  private and not in Git: re-run
  `python3 tools/rig_player_model.py player.glb player_rigged.glb`.
- **Native rotations on the calibrated pitch: built.** `--pose native` now
  plays calibrated clips with `--player-model`. Each bone's pitch rotation
  is the camera-to-pitch rotation times GEM-X's camera rotation, because
  the lifter only scales and slides the body along the line of sight. On
  No. 42 (motion regenerated with native rotations; camera joints within
  0.005 mm of the old file) all 57 placed frames rebuild the placed joints
  to 0.015 mm. `check_preview --native` rebuilds it independently: pitch
  joints 0.0003 mm, rotations 0.00001 degrees, 16 player bones along
  GEM-X's to 4e-12 degrees, signs continuous within 7 unbroken runs.
- **No. 42 foot slide: diagnosed, not fixed.** Of the 2.31 m/s median, the
  point where the camera ray through the foot meets the grass already
  moves 2.20 m/s; the body's distance adds 0.44 m/s. In pixels the planted
  foot moves a median 2.6 px (P95 5.8) against the grass between frames,
  while the camera fit misses the pitch lines by about 2.2 px and its
  focal length jumps by about 1 % between frames. The slide is at the
  calibration's noise level. The fix is C6 (anchoring planted feet, with
  camera-relative evidence reported separately), with steadier camera
  tracking.
- **AFC-MF-03 floor: fixed for display.** GEM-X's distance error on this
  uncalibrated shot became height error: soles it marks planted sat from
  -3 to +49 cm above the single clip floor (P10 to P90 32 cm, correlated
  -0.63 with distance). Each frame now takes its floor from its planted
  soles, interpolated between, never above the lowest sole. Planted soles
  are within 4.75 cm of the floor (the other foot touches when lower), no
  sole is below it, and frames with no planted foot float a median 3.3 cm
  (max 32.9 cm). Body-only playback still has no world trajectory, so
  world foot slide remains unmeasurable on this shot.
- **Twist ground truth: needs data.** Nothing in code can say which twist
  is right without hand-marked or motion-capture reference for these
  frames.
- **Checks.** hm_tests 463 passed; 71 Python tests passed. No. 42 with
  `--skinning linear` gives a byte-identical preview.mp4 and
  motion_record.json; frames.jsonl only adds `rig_thickness`,
  `rig_skinning` and `worst_joint`. Runtime unchanged (4.9 s for 97 body-only
  frames with dual quaternions; 70 s for the 107-frame No. 42 replay).

## Stage C4 • Native rotations on the 3D player, in its own proportions

C4 moves GEM-X's measured joint rotations onto the red player model, which
has different limb lengths, a different rest pose (arms down instead of
out) and different axes (glTF y-up). Each player bone turns the way its
GEM-X bone turned from rest, after the two rest poses are lined up bone
by bone. Positions then come from the player's own bones, so nothing
stretches, and the hips are raised or lowered by the ratio of the two
pelvis heights (1.097 here) so the legs reach the ground.

On AFC-MF-03 frames 2073-2169 (`--pose native --player-model`):

- **Bones point where GEM-X's point.** All 17 player bones match GEM-X's
  bone directions to 0.0000000000014 degrees (rounding). 16 join a parent
  and child in both skeletons; the neck stands for SOMA's two neck joints
  and is aimed at SOMA's head joint (before that fix it was up to 17.4
  degrees off).
- **Twist survives.** Twist about every limb bone matches native to
  0.0 degrees median and maximum (`compare_native.py`). Neck twist differs
  by at most 0.6 degrees and the head about its up axis by at most 1.9
  degrees, because the model's head axis is its own +Y. Under C2 the same
  bones were off by up to 46.4 (right upper arm, 2136), 32.6 (left upper
  arm, 2113) and 46.9 degrees (head, 2089).
- **Links keep the player's length** to 1 micrometre (checked on every
  frame); the 22 rig joints are logged with sign-continuous rotations.
- **Feet.** Lowest foot or toe joint against GEM-X's: native transfer
  median +2.0 cm (range -2.1 to +6.7); C2 sank the feet, median -7.5 cm
  (-9.1 to -4.8), because it kept GEM-X's hip height with longer legs.
  Foot contact proper is C6.
- **Mesh stretch** (edge length change before display relaxation): median
  p95 18.1 % for native and 18.1 % for C2; the worst single edge stretches
  3.8x (native) and 3.7x (C2) at frame 2124 in both, so it comes from the
  model's skin weights, not the rotations. Skinning is C7. (Since then:
  dual-quaternion skinning, see above.)
- **Validation.** Rigs are refused with a reason for a child before its
  parent, two roots, repeated names, missing landmarks, non-rotation binds,
  zero-length bones, centimetres instead of metres, and mirrored or
  left-right swapped skeletons; rest poses must survive a round trip
  through local rotations. Tests cover two body proportions, T- and A-pose
  binds, glTF and z-up axes, non-identity binds, wrist pronation up to
  179 degrees, a forearm twist bone taking half the hand twist, missing
  and extra fingers, a forward head, a turned foot and the local formula
  L_target = B_target A D A^-1 on 20 joints.
- **Regression.** No. 42 calibrated replay: preview.mp4 and
  motion_record.json byte-identical to base 72f1ed2; frames.jsonl only
  adds rig rotations and stretch. Foot slide unchanged (median 2.31 m/s).
- Runtime on 4 CPU cores: native playback with the player 4.7 s for 97
  frames, peak 210 MB (C2 4.9 s, 210 MB); with `--mesh-views on` 13.7 s,
  224 MB. Tests: 460 C++ passed; 63 Python passed.
- **Not yet.** Weight transfer acted on (C6 logs the centre of mass only); smoothing (C7).
  Native is still GEM-X's estimate, not ground truth. (Calibrated pitch
  playback and dual-quaternion skinning have been added since; see above.)

## Stage C3 • Native rotations, verified before retargeting

GEM-X describes the body with one rotation per joint, which joint
positions alone cannot fully show: a forearm can roll without its wrist
moving. C3 keeps those rotations and plays them exactly, so later stages
can drive a character with the measured twist instead of guessing it.

On AFC-MF-03 frames 2073-2169 (97 frames, 25 fps, regenerated directly
from the original video; source SHA-256 80e47827...6675c):

- **Exact playback.** Kinetica's own decoder (Python and C++) reproduces
  SOMA's joint transforms to at most 0.0018 mm and 0.00002 degrees over
  all 97 frames and 78 public joints, and the saved joints to 0.002 mm.
  The body shape is the same on every frame (spread about 1e-6), so one
  rest skeleton per clip is exact. SOMA's rest orientations are not the
  identity, and each joint's rotation is relative to them:
  L = O[parent]^T exp(aa) O[joint]; Hips takes the translation once.
  Procedural twist joints only move the mesh, not the 77 joints.
- **Gates.** One rule everywhere: the worst joint's straight-line
  distance. The writer refuses to save a file whose rotations do not
  reproduce its joints within 1 mm. `--pose native` refuses the same
  way and refuses files without native rotations or rest skeleton.
  (Calibrated pitch playback was added after C4.) Older body-only
  files have their levelling recovered by a rigid fit (2e-12 mm here).
  `check_preview.py --native` rebuilds the whole playback from the
  motion file and checks every logged rotation (0.1 degrees), position
  (1 mm), unit length and sign; on this clip the worst is 0.00016 mm and
  0.00001 degrees. It refuses a corrupted terminal-joint rotation, a
  missing frame and Codex's 1 m corruption at frame 2083.
- **Smooth signs.** Exported quaternions keep their sign from frame to
  frame within a shot, so interpolating them cannot spin. Before the
  fix: 446 sign reversals in upright_wxyz and 95 in rig_rotations_wxyz;
  now 0 in both, and 0 over No. 42's 57 placed frames.
- **C2 versus native twist** (`tools/compare_native.py`, each bone
  relative to its parent; C2 rotations come from the same run):

| Bone | Native twist range | C2 twist range | C2 minus native median / P95 / max (worst frame) |
|---|---|---|---|
| Hips heading | 197.8 | 197.7 | 0.9 / 2.6 / 3.1 (2111) |
| Neck twist (neck link) | 20.4 | 4.4 | 2.5 / 8.9 / 14.6 (2089) |
| Head turn (about head-up, vs chest) | 70.4 | 14.9 | 6.6 / 30.1 / 46.9 (2089) |
| Left upper arm | 38.8 | 84.9 | 7.0 / 19.9 / 32.6 (2113) |
| Left forearm | 30.6 | 17.6 | 6.0 / 16.8 / 22.5 (2091) |
| Right upper arm | 34.2 | 57.2 | 7.1 / 25.6 / 46.4 (2136) |
| Right forearm | 29.4 | 13.7 | 3.8 / 11.2 / 15.1 (2139) |
| Left thigh | 29.3 | 39.0 | 2.9 / 9.1 / 12.0 (2114) |
| Left foot | 14.5 | 0.5 | 5.2 / 10.1 / 10.9 (2152) |
| Right foot | 26.2 | 6.4 | 3.5 / 10.2 / 13.1 (2141) |

  Degrees. In plain terms: C2 over-twists the upper arms, gives the
  forearms about half their roll, barely turns the head (15 degrees
  against 70) and leaves the feet almost unrolled. The neck row is the
  neck joint's twist about the neck link, not head roll; the head row
  measures the head itself about its own up axis (Codex review). Native link lengths are constant to 0.0001 mm. The turn
  peaks at frame 2116 (15 degrees per frame) and the pass swing at 2152
  (left toe 13.7 m/s relative to the hips).
- **Not measured.** No independent annotations exist for this crop, so
  none of this says which twist is *right*; native is the model's own
  estimate, C2 is a geometric guess. The 12.4 px / 29.5 px figures are
  self-fit. With a 43.5 cm floor spread, world foot slide is not valid
  on this shot. Mesh distortion: see C4.
- **Regression.** The calibrated No. 42 replay (frames 91513-91619,
  `--camera lines`) built from base 72f1ed2 and from C3 gives a
  byte-identical preview.mp4 and motion_record.json; frames.jsonl only
  gains `rig_rotations_wxyz` (rechecked after the review fixes). Foot slide is unchanged at a median
  2.31 m/s (P95 3.84 m/s) over 15 samples, still a defect.
- Runtime on 4 CPU cores: writer rerun with cached features 19 s; native
  preview 4.8 s for 97 frames, peak 210 MB (positions mode 5.0 s, 208 MB).
  Tests after the review fixes: 442 C++ passed; all 60 Python tests
  passed in the GEM-X environment (which has PyTorch, so none skipped).

## Direct video reconstruction • Arsenal No. 8

On AFC-MF-03 frames 2073 through 2169, Kinetica followed a single
pixel selection (840, 580) on frame 2073 through 97 original frames
at 25 Hz. All boxes were detected. GEM-X and SOMA produced 7,469
native joint estimates. The checked C2 replay contains 2,134 rig
positions. Median projection difference against confident GEM-X
body observations was 12.37 px, P95 29.51 px at 1080p. This measures
internal agreement only. No independent depth labels are available.

No frame had a calibrated pitch. The estimated floor spread was 43.5 cm.
The standard replay centres the body on the hips. A separate private
comparison uses exactly the same C2 joints before display placement.
It estimates ground motion from the lower boot. The experimental yellow
ball detector found candidates in 80 frames. Ten missing frames were
filled by interpolation and the ball leaves view for the final seven.
The ball remains at ground height and contact timing is unverified.

On the small CPU host the private run staged the large weights one
at a time and used the Kinetica stages separately. The wrapper's
argument routing was unit tested. The source pass and checked replay
ran on real video. All three 97-frame videos decoded. 418 C++ and 30
Python tests passed. No new training or later milestone work.

## First private training result • 2D joint repair

The pilot learns three shared coefficients for filling a five-frame
gap in one joint from its trajectory and visible parent. The loss is
regularised least squares. 169 frames from five shots in AFC-MF-01
and AFC-MF-02 produced 553 overlapping training gaps. One 47-frame
shot in AFC-MF-03 produced 143 evaluation gaps. Of the 715 predictions
only 193 frame/joint pairs were distinct. Labels are visible MoveNet
estimates with score at least 0.5. The true joint was hidden from the
input for each gap. Measurements are in 1080p source pixels.

| Method | Mean | Median | P95 |
|---|---:|---:|---:|
| Linear | 23.28 | 19.16 | 55.54 |
| Cubic Hermite | 17.90 | 14.47 | 39.57 |
| Learned | 16.51 | 13.41 | 40.02 |

The learned estimate had lower average error but a slightly worse P95
than cubic. Ankle means were 17.20 versus 17.26 px. Only three wrist
gaps qualified. The worst individual prediction missed by 105.85 px.
The CPU fit was repeated with an identical checkpoint hash and report.
The holdout is too small to establish generalisation to real occlusions.
No 3D training, ball training or GEM-X fine-tuning took place. The C2
videos use the deterministic rig only. No training jobs remain active.

## Stage C2 • Joint limits and character reach

Claude's body-only path now uses C1 or C2. C2 fits a two-link chain to
each wrist and ankle. The bend can change by up to 8 degrees from the
capped source bend, with less correction near extension. Knee and elbow
flexion stop at 155 and 150 degrees. The bend plane can turn by 70 and
150 degrees respectively. Parent-relative swing is limited to 55 degrees
at the ankle, 45 at the toes and 40 each at the neck and head. These are
engineering estimates for this humanoid bind convention. There is no
muscle model, temporal foot lock or collision solver.

| No. 42 check | C1 | C2 |
|---|---:|---:|
| Body-only, median wrist and ankle distance to source targets | 7.34 cm | 4.14 cm |
| Calibrated replay, median difference from source projection | 1.99 px | 1.62 px |
| Same, 95th percentile | 3.40 px | 2.63 px |
| Local stance speed median, 15 joint steps | 0.645 m/s | 0.604 m/s |
| Same, 95th percentile | 1.514 m/s | 1.567 m/s |
| Same, maximum | 2.237 m/s | 2.303 m/s |
| Assisted ball projection difference, median | 0.58 px | 0.66 px |

Body-only used 161 frames at 30 Hz with the saved No. 42 crop features,
a new static-camera temporal run and SOMA. The difference between the
90th and 10th percentiles of estimated lowest sole height was 104.4 cm.
This invalidates a fixed floor for that moving crop. Body-only playback
centres the display on the hips and shows an overhead pose. This keeps
the source and rig measurements identical and does not recover jump
height. The calibrated comparison
used the earlier 107-frame 25 Hz source and the same local root track,
25 ball labels and four assisted touches. Fifty camera samples were
interpolated. The projection check compares the rig against model targets
with the same root, not independent human labels. Foot sliding persists.
All 21 links stayed fixed within 1 micrometre. The 16-frame calibrated
regression reproduced the Stage A motion record byte for byte. 418 C++
tests passed. No later milestones started.

## Stage C1 • Character proportions and surface deformation

The new player panel transfers rotations to Kinetica's 22 named joints.
The original 77-joint estimates remain separate. The baseline is
`61dff34`, the rigid transfer is `a65c249`, and the display surface
correction is `9cc4574`. We used the same private rig from `c69835b`
and the same 107 No. 42 poses at historical scale 1.06587 in both
renders. The model keeps its original red number 16 kit.

| Across local frames 113–219 | Original | C1 |
|---|---:|---:|
| Median absolute bone length error against rest | 5.76% | below 0.000001% |
| Largest error against rest, 21 links × 107 frames | 23.49% | below 0.000001% |
| Largest change in any bone length during playback | 3.31 mm | below 0.000001 mm |
| Median absolute change in mesh edge length | 8.82% | 0.79% |
| 95th percentile edge change | 18.14% | 15.25% |
| Worst edge change | 176.39% | 79.60% |
| Estimated local foot slide, median / p95 on 15 shared steps | 0.616 / 1.551 m/s | 0.645 / 1.514 m/s |
| Assisted ball pixel error, median / worst | 0.59 / 6.29 px | 0.58 / 6.28 px |

The major bone error was a mismatch with the character's proportions.
Frame-to-frame changes were much smaller. Keeping bone lengths fixed
moved the right hand up to 7.55 cm away from the original target at
local frame 177. Across joints the median change in projected position
was 1.99 px and the worst was 5.47 px before display grounding.

Surface results compare each unique triangle edge within each mesh
longer than 5 mm at rest, over all frames. The first rigid pass made
the worst shirt edge worse at 200.85%. Two nearby vertices followed
opposite arms. Alternative automatic weights also produced larger
outliers. C1 keeps the character's weights and relaxes severe edge
changes for twelve iterations at most. Residual deformation remains,
especially on the shorts. The method keeps the original rotated skin
normals and cannot prevent cloth clipping or recover muscle motion.

The local comparison follows grass motion, grounds the lowest boot
and refits the ball separately for each version. It uses 25 hand labels,
four guided touches and an assumed launch speed. The largest C1 ball
correction was 12.70 cm. The 15 stance steps require two adjacent
calibrated frames with the same ankle or toe contact score at least
0.5. These are estimates. No new GEM-X inference, foot locks or
independent 3D truth. The original 50 camera gaps still use interpolation.

Linux passed 410 C++ and 26 Python tests. A separate command-line
replay of 16 frames with the rig on the original line camera passed
the preview checker with 15 placements. Its motion record matched the
Stage A record byte for byte. That short replay uses pitch coordinates
and reports median slide of 2.97 m/s over five samples. Keep those
numbers separate from local grass motion. Other platforms are untested.

## Stage B • No. 42 camera

The revised camera follows the grass as the shot pans and zooms. It checks
the pitch markings before accepting a frame. No thresholds were loosened.
The comparison uses the same 134 decoded images, local frames 113–246
(match 91513–91646). All frame fingerprints matched.

| Check | Previous | Stage B |
|---|---:|---:|
| Accepted frames | 57/134 (42.5%) | 121/134 (90.3%) |
| Direct / tracked / interpolated / refused | 9 / 48 / 0 / 77 | 1 / 120 / 0 / 13 |
| Median marking error on accepted frames | 1.94 px | 1.75 px |
| Median camera movement error against grass, same 50 pairs | 3.17 px | 0.46 px |
| 95th percentile / worst on those pairs | 5.86 / 13.31 px | 0.61 / 1.20 px |
| Median / worst camera error at 15 original planted-foot steps | 2.1 / 4.4 px | 0.3 / 1.4 px |
| GroundLifter poses across all players | 427 | 1,090 |
| Poses on the same 57 accepted frames | 427 | 499 |

All 57 old frames survived. The kick at 210 (91610) now has a camera,
with 229 agreeing patches and 76.7% of markings explained. Across all
119 adjacent accepted pairs, median grass error was 0.47 px and worst
was 1.85 px. A separate template matcher checks camera displacement.
It cannot establish absolute 3D position or rule out every false fit.

Coverage missed the proposed 95% target. Frame 140 and frames 235–246
were refused. The original body interval has camera support on 106/107
frames. On the 57 shared frames, median worst-joint projection error per
pose rose from 0.78 to 1.49 px. The 95th percentile fell from 4.85 to
4.42 px. The populations differ because more poses passed. There was no
new GEM-X run. The saved foot movement still differs from local grass by
1.4 px at the median. Physical slide, joint accuracy and ball contact
remain open. The video uses the previous assisted ball track.

### Other checks

- On a synthetic pan, tilt and zoom with known pitch coordinates, the
  worst grid error fell from 671 mm in the first Stage B fit to 156 mm
  after fitting the physical camera jointly. This is a synthetic result.
- Resetting the camera at 150 evenly spaced match frames accepted the
  same 14 frames in both versions. Median marking error fell from
  1.63 to 1.44 px. Isolated frames cannot benefit from grass tracking.
- Both versions accepted 100/100 on match frames 96004–96103, one
  direct and 99 tracked. Median marking error rose from 1.411 to 1.415 px.
- Both detected the cut at 3918 on frames 3902–3931. Each accepted one
  direct and 15 tracked frames, refused 14 and interpolated none.
  Median marking error rose from 0.68 to 0.74 px.
- All 400 C++ tests and 21 motion Python tests passed on Linux.
  The 134-frame preview passed the checker. A 16-frame legacy replay
  using `--camera lines` matched the Stage A preview video byte for byte.
  See [README.md](README.md#stage-b-camera-checks) for the comparison.

## Stage A • No. 42 replay

The saved 107-frame source matches the new record field for field. The
solver kept all 8,239 camera joint positions and produced 4,389 pitch
positions on the 57 calibrated frames. The other 50 have no pitch
placement. The largest change from the source projection was 2.189 px
at RightToeEnd on local frame 174. This is a change due to placement.
True 3D error is unknown.

The red rig used a historical manual scale of 1.06587. The matching
solver returned 1.09006847 (1.861 m). With that scale, median ball error
against its own fitted image samples changed from 0.714 to 0.685 px.
The largest correction increased from 13.72 to 14.91 cm at local frame
169. The four touch hints are manual. Local kick frame 210 has an
interpolated camera. Foot slide and depth ambiguity remain unresolved.

The 107-frame file predates the raw rotations and observation scores.
Verified the new writer's channel conversion using a separate saved
161-frame GEM-X result from the earlier crop trial. The five parameter
arrays and 2D observations survived JSON conversion exactly. Checked
joint names and parents against the local SOMA asset. No fresh GEM-X
inference was run. These two clips use different timing and cameras.

Linux checks passed 397 C++ and 20 Python tests. The legacy scale
regenerated both old GLBs byte for byte. Both new GLBs passed the
Khronos validator with zero errors or warnings. The rig check recovered
107 independent ball frames and 22 joints with maximum hip-relative error
6.71 × 10⁻⁸ m or less. The review decoded to 107 frames at 25 fps with
all projected joints and ball rings inside the crop. Separately, a full
CPU preview with saved 16-frame motion on match frames 91563–91578
passed the frame checks with 15 pitch placements. See NEXT.md to replay.

## Milestone 4 measurements

The same 150 full-resolution frames from the registered 25 fps broadcast
went through both solvers, one frame at a time, with no previous camera.
Frame indices are `floor(i × 145462 / 150)` for i from 0 through 149.
The original build came from `a64371b`. The new solver uses line
correspondences and a halfway-line and circle fit. It tries up to four
distinct refined assignments in score order. Both use the same acceptance
thresholds, supported line merges, two-direction scoring and trimmed error.

| Measure | Original | Correspondences |
|---|---:|---:|
| Match frames accepted | 3/150 (2.0%) | 14/150 (9.3%) |
| Simulated pan and zoom views accepted | 12/18 | 18/18 |
| Simulated views within 2 m at every visible grid point | 11/18 | 18/18 |
| Worst visible grid error among accepted simulated views | 3.00 m | 1.01 m |

The match result is a net gain of 11 frames. The two sets of acceptances
do not overlap. The new solver refused frames 8727 and 74670 for leaving
35% and 43% of detected markings unexplained. On frame 41699 it found
117 visible model samples against a minimum of 120. Inspection showed
offsets on arcs in two of the original overlays. The new overlays follow
the major markings with some residual offsets. Frame 11636 includes a
replay graphic. No surveyed positions are available for the match.
These are development samples, including close-ups. They measure solver
acceptance, not absolute accuracy or the fraction of playable seconds.
The earlier 8/150 in HANDOFF.md did not specify frame indices.

The simulation uses the 1280×720 renderer from test_pitch_calibration.cpp,
nine panning angles, two focal lengths and a visible pitch grid. The
measurement permits a half-turn because the pitch markings are symmetric.
The regression requires at least 15 of 18 within 2 m. The previously
refused 1760 px focal-length example now has a measured worst grid error of
0.83 m. It has an accuracy test plus a separate refusal test at 2640 px.

## Measured footage

The selected wide shot starts on a successful full solve, then follows
the camera across 99 additional frames. The second clip includes a cut.
Both are from the owner-supplied match in [FOOTAGE.md](FOOTAGE.md).
Commands to reproduce the runs are in [README.md](README.md).

| Measurement | Wide shot | Cut example |
|---|---:|---:|
| Zero-based inclusive frames | 96004–96103 | 3902–3931 |
| Frames with camera and poses | 100/100 | 16/30 |
| Person poses accepted | 990 | 177 |
| Speed samples in m/s | 925 | 160 |
| Maximum lower ankle distance above grass | 0 m | 0 m |
| Median of worst joint reprojection error per accepted pose | 0.434 px | 0.039 px |

Local ID P3 appears in all 100 frames of the wide shot. Between 8 and 11
people were lifted per frame. At frame 3918 the cut detector discarded
the previous camera, tracklets and speeds. No poses were drawn during
the 14 uncalibrated frames that followed, including the cut frame.

GroundLifter places the body in a vertical plane facing the camera.
Reprojection checks consistency with the input keypoints. It cannot
establish the accuracy of the original keypoints, limb depth, ground
scale or speed. Grass contact is a constraint applied independently to
each frame. Sliding, jitter, airborne motion and identity switches have
not been validated. A short history estimates speeds, and samples can be
missing after a gap, implausible move or reset. The two example clips
cannot establish match-wide continuity or cut detection reliability.

## RTX preview check, 15 December 2026

Milestone 4, branch `codex/m4-performance`, executable revision `5f076b2`.
Tested on one RTX PRO 6000 Blackwell Server Edition with 8 vCPUs and
128 GiB RAM, Ubuntu 24.04, CUDA 12.8 PyTorch 2.10.0 and ONNX Runtime GPU
1.24.4. Both ONNX sessions selected CUDA. The final C++ suite passed 393
tests on the rental and on Linux CPU. The Python suite passed 13 tests.

The private 25 fps extract starts at original frame 91400. The 134 decoded
frames from local index 113 through 246 match the full match at 91513 through
91646 by SHA-256. The original-frame example in README uses the same player.
No. 42 was selected by pixel (493, 548) on local frame 163, original 91563.

| Stage in seconds | 32 frames per batch | 16 frames per batch | Reuse 16-frame batch features |
|---|---:|---:|---:|
| Measure camera and players | 20.69 | 20.47 | reused |
| GEM-X and body reconstruction | 48.08 | 39.45 | 28.69 |
| Render from measurements | 4.73 | 4.74 | 4.74 |
| Check video and placements | 0.53 | 0.49 | 0.50 |

The 16-frame batch run took 69.42 s including launcher startup and the
additional grass-flow check. Reusing measurements and features took 38.34 s.
These are single runs. The first run overlapped a measurement test and
included first-use setup. Both larger networks ran on each fresh pass.
Warm-up and load differed, so these timings cannot isolate batch size.
An earlier isolated CPU reference on a different machine took 304 s for
GEM-X alone (upstream 7b093b7). The comparison is hardware-specific.

- The fresh passes measured 134 frames identically. GEM-X produced 77 estimated
  joints for 107 frames. It used interpolated camera inputs for 50 frames.
  Only the 57 calibrated frames have a 22-joint body placed on the pitch.
  The last 27 frames fall beyond the last accepted camera.
- The median projection error against the model's own 2D observations was
  2.46 px. This measures internal agreement. The fitted camera still causes
  implausible speed spikes and foot sliding, median 2.35 m/s over 15 samples.
- Recomputing motion from cached features changed saved camera-space joints
  by at most 0.015 mm and produced a different video hash. Redrawing the
  saved first motion directly took 5.41 s including checks. All measurements
  and the original MP4 matched byte for byte (SHA-256
  `4850fb41c2a2a776a8f029f568895e9156678b9ec50e559ed5a345fee35f70d6`).
- On the two-core Linux CPU before the upstream line finder update, the
  standard preview without GEM-X went from 157.87 to 94.62 seconds.
  Replay took 10.55 seconds. All original fields and the video matched
  across those runs. The GPU run accepted one more player pose across the
  clip (428 vs 427). CPU and GPU results are not interchangeable.

## Red rig review, 15 December 2026

The preview asset uses the existing red player and Kinetica's 22-joint
hierarchy. On the 107-frame No. 42 RTX motion, the GLB round trip changed
hip-relative joints by less than 0.001 mm. Both files passed the Khronos
glTF validator with zero errors and warnings. This checks the export.
It gives no independent proof of physical accuracy.

The ball track used hand labels, circular template matching, four
hand-selected contacts and a 3.1 m/s initial vertical speed for the
pass. Contact fitting moved the estimated ball centre up to 0.1373 m.
Against the image observations the fitted ball projected to a median
0.714 px error, maximum 6.31 px. Of the 107 frames, 57 have a calibrated
camera. All 107 appear in the local animation, including 50 frames using
interpolated camera inputs. The official pitch placement gates remain
unchanged. See the README for the limitations.

## Build and outstanding work

- Linux x86-64 CPU, GCC 14.2, OpenCV 4.10 and ONNX Runtime 1.20.1. The
  Release suite passed 377 tests with both registered weights present.
  With the GEM-X work (GCC 13.3, OpenCV 4.6, Release) it passes 393,
  including 15 for reading and placing GEM-X's body, and the Python stage
  passes its 13 tests (`python3 -m unittest tools/test_kinetica_gemx.py`).
  Tests on Apple Silicon, CoreML and Windows remain outstanding.
- The preview has four views: broadcast, 3D skeleton, 3D player and overhead
  (1920x1080). The 3D player is a shaded body of rounded segments drawn around
  the lifted joints, with shirt, shorts and sock colours sampled from the frame.
  Its thickness, head size and boots are display choices, not measurements;
  boots point straight down because COCO-17 has no toe point. A limb appears
  only where the skeleton view also draws it.
- NVIDIA GEM-X (single-camera 3D body, 77 joints) is now wired into the
  preview for one followed player; see the README section and
  GEMX_HANDOFF.md. The owner has not reviewed it yet. First run: shirt
  number 42, frames 91513–91619 (107 frames, 4.3 s), Linux x86-64 CPU.
  - The first GEM-X run shared the CPU with compilation and took 10 min 34 s. It decoded exactly the frames the
    preview saw: all 107 decoder timestamps are identical, and the
    thumbnails match best with no frame shift.
  - GEM-X's 3D joints, projected back into the video, sit on its own 2D
    keypoints to a median 2.5 px (p95 5.5 px) in 1080p.
  - 57 frames had a calibrated camera and were placed on the pitch. The
    other 50 are left off the pitch; GEM-X still sees them, with a camera
    interpolated from the neighbours.
  - 22 placed frames have a planted foot. Each one on its own gives a
    height between 1.81 and 1.90 m; the single body chosen is 1.86 m.
    Placing moves the joints by at most 2.1 px (median 0.7 px) from GEM-X's
    own picture, so the pose is not bent to fit.
  - Where a foot is planted, GEM-X's foot and the older GroundLifter's
    ankle agree across the pitch (within 0.1 m on 14 of 17 frames). Along
    the camera's line of sight they differ by 0.3–0.8 m (median 0.5 m).
    About 0.3 m of that is expected, because GroundLifter puts the ankle
    itself on the grass, while a real ankle sits about 7 cm above it.
  - **Not solved: foot sliding.** A planted foot slides at a median
    2.3 m/s (p95 3.8 m/s, 15 samples); it should be near zero.
    `tools/check_foot_slide.py` compares the motion with the grass in the
    video. GEM-X's foot moves with the grass to a median 1.4 px, but the
    camera fit disagrees with the grass by a median 2.1 px (worst 4.4 px).
    At this distance 1 px is 1–4.5 cm on the grass. The fitted camera
    position also jumps between 41 and 52 m behind the halfway line within
    this one shot, trading distance for zoom. The camera fit is the larger
    cause.
  - **Not solved: distance wobble.** Without a planted foot, GEM-X's own
    distance estimate wobbles by about ±1 m at 45–50 m, so the hips jump.
    Their frame-to-frame speed has a median of 7.5 m/s (worst 29.5 m/s),
    while the player jogs at 2.5–3.6 m/s overall. Between frames that both
    have a planted foot it is a median 3.1 m/s.
  - One licence question is open for the owner (see MODELS.md). The GEM-X
    stage has not been run on a Mac or on Windows.
- The preview uses YOLOX-s and MoveNet SinglePose Thunder. See
  [MODELS.md](MODELS.md) for Apache-2.0 sources, training data, limits and
  pinned hashes. No research-only body7 weights or Ultralytics are used.
  Legacy training scripts with incompatible dependencies remain off limits.
- Keep the original MIT copyright notice. Never commit media or weights.
- Milestone 3 remains unverified. The separate PlayerIDManager still
  has a 22-identity cap. This preview uses only short-lived PoseTracker
  associations within each continuous calibration.
- Milestones 5 and 6 have not started. UE5 Mannequin mapping, FBX export
  and the full analysis and quality report are missing. The full tool
  still lacks the required depth model. The old fake depth path was removed.
- Embedding, classifier, style and generation weights are absent. The
  separate MotionEmbedder can return hand-built features. Streaming lacks
  clip filtering, classification, clustering and structured database export.
  These modules play no part in the preview.

## Historical Milestone 2 measurements

The following numbers are from the earlier 40-second CC0 school clip
on Linux x86-64 with four CPU cores. That run used RTMPose body7,
which is excluded from every current download profile. The figures
cannot be applied to the new model pair.

| Profile | Detector | Pose | Detections/frame | Detect ms | Pose ms | **FPS** |
|---------|----------|------|-----------------|-----------|---------|---------|
| fast | YOLOX-tiny 416 | RTMPose-t | 12.6 | 40.6 | 114.3 | **5.66** |
| default | YOLOX-s 640 | RTMPose-s | 16.5 | 118.9 | 194.8 | **2.97** |
| accurate | YOLOX-m 640 | RTMPose-m | 14.8 | 229.4 | 307.3 | **1.79** |

## Audit evidence (2026-12-13)

Measured on an **x86_64 Linux** container (4 cores, GCC 13.3, CMake 3.28,
OpenCV 4.6.0, Eigen 3.4.0, nlohmann/json 3.11.3). **Not** verified on Apple
Silicon macOS or Windows.

| Check | Result |
|-------|--------|
| CMake configure | Pass (3.7 s, system deps) |
| Build (Release, tools + tests + demo) | Pass, 0 errors |
| `hm_tests` | **229 / 229 pass** |
| `hm_demo -v` | Pass — 195 frames → 5 segments → 3 clips → 3 exported (40 ms) |
| `kinetica_analyse_match <video>` with no models | **Exits 1 with a clear error** (correct) |

The original audit predates real ONNX inference and removal of the
synthetic depth fallback. The demo exercises synthetic inputs only.

### Modules covered by the original audit

| Module | Namespace | Tests | Notes |
|--------|-----------|-------|-------|
| Core Types | `hm::` | 33 | 22-joint skeleton, 6D rotation |
| MathUtils | `hm::` | 26 | Euler/quat/6D round-trips, FK |
| Config I/O | `hm::` | 12 | Full round-trip incl. feature flags |
| M2: Skeleton Mapping | `hm::skeleton::` | 12 | COCO-17 → 22-joint |
| M3: Signal Processing | `hm::signal::` | 16 | Outlier, Sav-Gol, Butterworth, quat smoothing |
| M4: Segmentation (heuristic) | `hm::segmenter::` | 15 | Velocity/angular heuristics only |
| M7: Export (BVH + JSON) | `hm::xport::` | 22 | BVH verified to load in Blender |
| Tracking | `hm::tracking::` | 8 | Hungarian + ReID, persistent identities unverified |
| Canonical Motion | `hm::motion::` | 9 | Limb stabilisation, local-space |
| Analysis / Fingerprint | `hm::analysis::` | 8 | 18D feature vectors |
| Dataset / Clip extraction | `hm::dataset::` | 11 + integration | Quality filter, DB export |
| Logger | `hm::` | — | Untested but trivial |
