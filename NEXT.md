# Kinetica • shared checkpoint for Codex and Claude Code

Independent review of 0025fbe is in [C3_REVIEW.md](C3_REVIEW.md). Claude resolved all four findings (response at the end of that file); C3 is the C4 baseline. C4 and the follow-up fixes below are ready for review.

**Working branch is codex/m4-body-c2.** The owner requested body-only playback with C1, C2 limits and then training. Claude Code owns all C3–C10 coding and testing. Codex is available for independent review. Read [HANDOFF.md](HANDOFF.md) in full first, then [CLAUDE_HANDOFF.md](CLAUDE_HANDOFF.md), [CLAUDE.md](CLAUDE.md) and [GEMX_HANDOFF.md](GEMX_HANDOFF.md). Use [STATUS.md](STATUS.md) for the later measurements, [README.md](README.md) for commands, [MODELS.md](MODELS.md) and [FOOTAGE.md](FOOTAGE.md) for rights. See [M4_PLAN.md](M4_PLAN.md) for the proposed order and responsibilities.

## Active assignment for Claude Code

Read [CLAUDE_C3_C10.md](CLAUDE_C3_C10.md) after the required handoffs.
Start C3 from this branch. The owner wants all implementation work delegated
to Claude. The previous role split is historical. The first task is to
verify native SOMA rotation playback before fitting the red player.
No C3 implementation has been claimed or started by Codex. Report the
first commit and evidence here when work begins.

### Owner decision on approvals (16 December 2026)

"Don't ask for permission anymore you have permission to do whatever you
need to do wherever". Claude Code no longer stops for the owner's OK
between stages; it reports evidence at each checkpoint and carries on.
C6 started and reached its checkpoint (below).

### Owner direction: Kinetica is the animation (16 December 2026)

"we're here at kinetica to get rid of the need for motion capture and make
hyper realistic animations out of nothing that can be used for games". The
ball and cones (`--ball`) are scene dressing for the Unreal side; they stay
optional and get no more time here. Order agreed: C7 smoothing, then a game
export of the finished animation (glTF on the player skeleton, root motion),
then measuring against licensed motion capture (ask before any dataset).

### C7 checkpoint (Claude Code, 16 December 2026) • ready for review

```
Commits: f73dfbc smoother module + 9 tests; then preview --smooth on with
foot lock, check_c7, docs (this commit).
Files: signal/MotionSmoother.h/.cpp, tests/test_motion_smoother.cpp,
kinetica_preview.cpp (pre-pass, smoothing, foot lock, c7 record),
tools/rig/native.py (check_c7), check_preview.py, test_native_motion.py.
Command:
  kinetica_preview CLIP OUT --motion M --player-model assets/player_model/player_rigged.glb --pose native --solve on --plant on --smooth on [--mesh-views on]
  python tools/check_preview.py OUT --motion M --native
Results: STATUS.md "C7". Joint jerk median down 1.5-2.6x on 5 clips; held
boots 0.00-0.01 cm median slip, worst 0.85 cm; kick boot keeps 95-98 % of
its speed at the same frame; fast 25 fps sprint keeps 83 %.
Open: body-only only; fingers not smoothed; cutoff fixed at 6 Hz.
Next: game export (glTF animation with root motion on the player skeleton).
```

### Owner direction: one program (16 December 2026)

"this should all be one software". Added the Kinetica app: `kinetica
VIDEO` runs every stage in one window and saves a checked game file.
Next for it: an installer per platform (bundle GEM-X's Python or move GEM-X
to ONNX), and a Mac / Windows run by the owner.

### Apple GPU checkpoint (Claude Code, 16 December 2026)

```
Owner: "Add Apple GPU support for GEM-X" (new Mac mini, M-series, 32 GB).
Files: tools/kinetica_gemx.py (--device mps, auto order cuda > mps > cpu,
MPS CPU fallback, motion stage and SOMA on CPU, ONNX output on the input's
device), tools/compare_gemx_runs.py, app: gemxEngine() picks PyTorch/MPS
for normal runs on Apple Silicon, KINETICA_GEMX_BACKEND override.
Results: STATUS "Apple GPU for GEM-X". Unit tests; CPU run unchanged.
Open: first Apple GPU run, speed and CPU comparison on the owner's Mac.
```

### Mac installation pack checkpoint (Claude Code, 16 December 2026)

```
Owner: "Give me an installaton pack for my Mac" (Mac mini 2018, Intel
i7-8700B, macOS 15.7.9). No Mac reachable from the build machine.
Files: installers/mac/{install.command, uninstall.command, READ ME FIRST.txt,
environment.yml, requirements.txt, kinetica-icon.png}; app: macOS file
chooser, FFmpeg for video input; OnnxInference.cpp and kinetica_gemx.py:
CPU instead of CoreML on Intel Macs.
Results: STATUS "Mac installation pack". Mac package versions run the
whole pipeline on Linux; installer ran end to end with macOS commands faked.
Open: first real run on the Mac (owner); Windows installer.
```

### Kinetica editor checkpoint (Claude Code, 16 December 2026)

```
Owner: "Let's make it look a bit more technical like a unity or something
not ai slop", then "Build it into the real app". This owner request
overrides the Phase 3 hold on a GUI, for the app only (hm_studio in
kinetica/gui stays as it was).
Files: tools/kinetica_app.cpp (rewritten: Dear ImGui editor),
tools/app/AppPipeline.h/.cpp (stages on a worker thread, cancel),
tools/app/AppResult.h/.cpp (reads a result folder, never throws),
tests/test_app_result.cpp, CMakeLists (HM_BUILD_APP: ImGui 1.91.8 and GLFW
fetched or system, OpenGL), assets/fonts (Inter, JetBrains Mono, OFL).
Command:
  kinetica VIDEO [--fast] [--pick F:X,Y] [--quit-when-done]
  kinetica --open VIDEO_kinetica
Results: STATUS "Kinetica app". Full run in the editor exit 0, check OK,
8 min 8 s on 4 CPU threads; click-to-pick recorded; 524 tests pass.
Open: not yet run on a Mac or Windows; no installer.
```

### GEM-X on ONNX checkpoint (Claude Code, 16 December 2026)

```
Owner: "Convert GEM-X to ONNX so it runs faster".
Files: tools/export_gemx_onnx.py (new), tools/kinetica_gemx.py (--backend
onnx, --onnx-precision fp32|int8, manifest/SHA checks), test_kinetica_gemx.py
(OnnxManifestTest), kinetica_app.cpp (ONNX when exported, --fast),
gemx_requirements.txt, MODELS.md, README, STATUS "Faster GEM-X".
Command:
  python tools/export_gemx_onnx.py --models models/gemx
  python tools/kinetica_gemx.py CLIP FRAMES OUT --seed-px F:X,Y --body-only --backend onnx [--onnx-precision int8]
Results (own shot clip, CPU): 32-bit ONNX matches PyTorch (pose median
0.1 mm), 350 -> 314 s; 8-bit 173 s, pose median 4 mm, worst 16 cm in
mid-air frames; the whole pipeline and game export check pass.
Open: CoreML / DirectML / CUDA speed unmeasured; 8-bit checked on one clip;
heads and SOMA still PyTorch, so GEM-X's Python is still needed.
Next: owner run on the Mac mini; then an installer.
```

### Grounding checkpoint (Claude Code, 16 December 2026)

```
New owner clip (friend's run-up and shot; white-socks player, frames 0-127
followed). GEM-X floated him 0.5-1.3 m up during the run-up; the C7 foot
lock never let go of a corrected leg. Added --ground on
(motion/Grounding.h/.cpp, 6 tests) and fixed the lock's fade. Shot clip now
passes check_preview and check_gltf_animation. Footage and outputs stay out
of Git (owner's private Drive / scratch only).
Command (recommended for body-only clips):
  kinetica_preview CLIP OUT --motion M --player-model assets/player_model/player_rigged.glb --pose native --ground on --solve on --plant on --smooth on --export OUT.glb
Open: GEM-X foot contacts drop out on fast pans (run-up steps not planted);
AFC 03 floor sinks as well as rises.
```

### C10 checkpoint: game export (Claude Code, 16 December 2026) • ready for review

```
Files: export/GltfAnimation.h/.cpp (glTF writer, root joint insertion),
tests/test_gltf_animation.cpp, PlayerModel (skinRotations/skinPositions,
skinJointNames/Parents), kinetica_preview.cpp (--export, --export-root),
tools/check_gltf_animation.py + tools/test_gltf_animation.py.
Command:
  kinetica_preview CLIP OUT --motion M --player-model assets/player_model/player_rigged.glb --pose native --ground on --solve on --plant on --smooth on --export OUT.glb [--export-root in-place|motion]
  python tools/check_gltf_animation.py OUT.glb OUT --motion M
Results: STATUS.md "C10". 10 exports, every joint within 0.0001 mm of the
preview; Khronos validator 0 errors, no warnings beyond the source model's.
Open: not yet imported into a real engine (owner to try UE5/Unity); GEM-X
height drift (AFC 03 floor spread ~31 cm); body-only clips only.
Next: owner engine test; then measure against licensed motion capture
(ask before using any dataset).
```

### Hands and wrists handed to Codex (16 December 2026)

The owner wants finger motion and realistic hand and wrist movement. GEM-X's
own fingers barely move, so the brief adds forearm twist bones, anatomical
wrist limits and real hand evidence from a permissively licensed hand model
where the hands are visible. Codex takes it: read
[CODEX_FINGERS.md](CODEX_FINGERS.md). Test clips are in the owner's private
Drive folder "Kinetica hands (private)". No code has changed for it yet.

### Hands merged with C6 (Claude Code, 16 December 2026)

codex/hands (fbb9abf, branched before C6) is merged into
claude/m4-native-motion. Hands and planted feet run together:
`--solve on --plant on` (hands are on by default; `--hand-image off` for
the bounded native pose alone). On all five clips check_preview.py
--native and check_hands.py pass, and C6's held-boot slide is unchanged
(e.g. No. 42 0.11 cm median, walk-back 0.05 cm). The player panel shows
the hand status above the rig label. hm_tests 499 passed from the repo
root (497 + 2 model-dependent skips from build/); boot-marker tests now
find the GLB from the source tree like the hand tests. Seen on the
walk-back close-up (frame 275): the left index point matches the video;
the right hand's pointing index is missed (fingers half open).

### C6 checkpoint (Claude Code, 16 December 2026) • ready for review

```text
Owner: "Start C6 while Codex does the hands" (no approval stops).
Commits: 81edfbd states, anchors, centre of mass, boot markers + tests;
9037860 sprint landings, per-axis planting, lifting toes let go;
e4d8ff1 preview --plant on; 44d0f28 checker; af951e4 panel label.
Files: motion/FootPlanting.h/.cpp, tests/test_foot_planting.cpp,
skeleton/BodySolver (point targets), PlayerModel (bootMarkers),
kinetica_preview.cpp, tools/rig/native.py (check_c6), check_preview.py,
test_native_motion.py; README, STATUS.
Commands:
  kinetica_preview CLIP OUT --motion M --player-model assets/player_model/player_rigged.glb --pose native --solve on --plant on [--mesh-views on]
  (No. 42: add --camera lines --workers 1)
  python3 tools/check_preview.py OUT --motion M --native
Results: STATUS.md "C6". Held boots slide 4-11 cm (median) -> 0.05-0.14 cm,
worst 0.77 cm; No. 42's 15 stance steps 9.1/16.6 cm -> 0.1/0.3 cm; feet
0.1-2 px further from the picture (self-fit); +7 % time; off unchanged.
hm_tests 495 passed; Python 86 passed, 1 skipped (run from the repo root).
Open: body-only heights still jump (about 2 cm vertical wobble on held
points); contacts are GEM-X's own; centre of mass logged only.
Next: C7 (smoothing and a floor estimate for body-only clips).
```
### Hands and wrists • codex/hands • awaiting owner review

Based on 3076071. See [CODEX_FINGERS.md](CODEX_FINGERS.md), README for
replay commands and STATUS for results across five clips. The rig and
preview use the native77 points already saved with the footage. No extra
model or training. Preserve the 22-joint core and private media boundaries.

The index rises but misses the lips. Investigate wrist placement relative
to the face, occlusion and finger collisions before claiming contact.
Check the increase in whole-mesh stretch in STATUS. Keep the old rig's
byte comparison. Stop for review here. C6 remains on hold.

### C5 checkpoint (Claude Code, 16 December 2026) • ready for review

```text
Owner: "Yes start" (C5). Stays in Milestone 4.
Commits: a9ba4a9 solver + tests, 1b626f3 preview --solve on, 0eb564c checker.
Files: skeleton/BodySolver.h/.cpp, tests/test_body_solver.cpp, CMakeLists,
kinetica_preview.cpp (BodyFit, solveBody, c5 record), tools/rig/native.py
(check_c5), check_preview.py, test_native_motion.py; README, STATUS.
Commands:
  kinetica_preview CLIP OUT --motion M --player-model assets/player_model/player_rigged.glb --pose native --solve on [--mesh-views on]
  (No. 42: add --camera lines --workers 1)
  python3 tools/check_preview.py OUT --motion M --native
Results: STATUS.md "C5". Feet 3 cm -> 1 cm from GEM-X's; hands and feet
roughly halve their picture error (self-fit); bones within 13.5 deg of
GEM-X's; mesh stretch +0.2 points; off is byte-identical.
hm_tests 476 passed; Python 82 passed.
Open: No. 42 feet turn slightly faster frame to frame (p95 +1.5 deg/frame);
elbow sideways limit is loose; no independent 2D/3D labels yet.
Next: C6 (foot contact) builds on this solver: per-foot contact states
pin the planted boot through the same feet targets.
```

### Owner decision on the fitted kit (16 December 2026)

Owner reviewed the fitted kit (merged into claude/m4-native-motion at f514a5a):
for now the player only needs to look right in Kinetica's own preview.
Making it work outside Kinetica (stock glTF viewers, Unreal: the same
surface solve at runtime or baked geometry) is deferred. Do not start it
without the owner's go-ahead.

### Fitted kit checkpoint • Codex • awaiting owner review

Owner asked to remake the player to address deformation. Branch
`codex/mesh-stretch`, from the independent review of Claude's 48d8061.
Model e9effbc, skinning 8b15e00. Read the fitted kit section of STATUS.md.
The two changes belong together. The model alone has worse raw strain.

Rebuilt the test GLB with tools/rig_player_model.py. Ran hm_tests from
the repository root (463 passed and two model checks skipped, both passed
on rerun with the registered local files). Python ran 78 tests across
test_fast_preview, test_joint_gaps, test_kinetica_gemx, test_native_motion
and test_rig_player_model with KINETICA_PLAYER_GLB pointing at player.glb.
The skipped PyTorch test passed in the GEM-X environment.

Private mesh replay used the two supplied native JSONs through nativePlayback
or placeMotion and pitchNative, transfer, poseRotations and meshViews.
The final build reproduced all 154 rendered frame measurements. Compared
the prior rig with the rebuild on four views and checked the worst frames.
No clips, motion or weights added to Git. No fresh inference, full match
video alignment or end-to-end check_preview run. The 57 placed poses
for No. 42 are concatenated with gaps omitted. Prior and updated rig use
the same frames. No. 42 identifies the motion, the test kit is still 16.

Next action is owner visual review. If continuing, assess compression
at 2136, elbow shape, garment intersections and runtime on unseen motion.
Stay in Milestone 4.

### Independent mesh review of 48d8061

Partial improvement. Keep the mesh task open. The updated rig visibly exposes the thighs through the shorts at AFC-MF-03 frame 2124 and No. 42 frame 91523. Compare both rigs from the front and side. Test clothing penetration separately from edge change and check the skin and garment weights around the same thigh before further smoothing.

Correction to the numbers below and in STATUS. SurfaceConstraints.h lines 51–71 return absolute relative change, |length / rest - 1|. For maxima above 1 the edge must have elongated, so add 1 for the length multiple. Record signed length ratios separately in future, including a test for an edge that doubles.

| Saved motion | Frames used | Median P95 change, previous to updated | Peak length multiple, previous to updated | Median P5 thickness, previous to updated |
|---|---:|---:|---:|---:|
| AFC-MF-03 | 97/97 | 17.9% to 9.0% | 4.65x to 3.70x | 0.865 to 0.776 |
| No. 42 | 57/107 placed | 14.1% to 7.3% | 3.06x to 2.23x | 0.880 to 0.797 |

Replayed saved motions directly in a private C++ harness using nativePlayback or placeMotion and pitchNative, rotation transfer, poseRotations with dual quaternions and meshViews. Used the same static player with the previous C2 rig and the pushed rig. Edge measurements precede display relaxation. Skipped unplaced pitch frames. No new inference, full-video alignment or end-to-end preview validation. Focused tests passed (82 C++, 77 Python across environments including the PyTorch rerun). Review only. No engine changes.

### Mesh stretch handed to Codex (16 December 2026)

The owner says the stretch is still really bad after the rig re-weighting
below. Codex takes it over: read [CODEX_MESH_STRETCH.md](CODEX_MESH_STRETCH.md).

### Rig re-weighting checkpoint (Claude Code, 16 December 2026) • ready for review

```text
Owner: "Mesh stretching is still really really bad". Stays in Milestone 4.
Files: tools/rig_player_model.py (straight spine, unwrap_limbs,
limit_limb_reach, smooth_on_surface), tools/test_rig_player_model.py,
STATUS.md, README.md, NEXT.md. No C++ change.
Evidence: AFC-MF-03 native P95 stretch 17.9 % -> 9.0 %, worst edge
4.65x -> 3.70x; No. 42 calibrated native 14.1 % -> 7.3 %, 3.06x -> 2.23x
(worst-edge length ratios, corrected after Codex's review).
Both pass check_preview.py --native. hm_tests 463 passed; Python 77 passed
(1 skipped without KINETICA_PLAYER_GLB).
Not done: the private player_rigged.glb must be regenerated by the owner
or in the main checkout (GLBs are never committed).
```

### After-C4 fixes checkpoint (Claude Code, 16 December 2026) • ready for review

```text
Owner approval and scope
  Owner: "Fix the things that aren't right" (the C4 limits). Stays in
  Milestone 4. Parts of C6 and C7 used: dual-quaternion skinning and its
  measurements (C7); slide diagnosed only (C6 not started).
Writer, reviewer and files claimed
  Writer Claude Code; reviewer Codex. PlayerModel.h/.cpp (Skinning,
  thickness, stretchJoint); SurfaceConstraints.h (worst vertex);
  kinetica_preview.cpp (--skinning, PitchNative, calibrated --pose
  native); test_player_model.cpp; tools/rig/native.py
  (check_pitch_playback); check_preview.py; kinetica_gemx.py
  (floor_heights); test_native_motion.py; test_kinetica_gemx.py; docs.
Branch, last code commit, pending edits and any running process
  claude/m4-native-motion. 449c37d skinning, f9c9556 pitch playback,
  7d4606c pitch checker, 7dd7901 body-only floor. No process running.
Exact command, environment, exit status and strongest result
  Linux x86-64, 4 CPU cores, no GPU, Release. hm_tests 463 passed; 71
  Python passed. No. 42: kinetica_gemx.py regenerated (342 s), then
  kinetica_preview --camera lines --motion M --player-model P --pose
  native (exit 0, 70 s); check_preview --native exit 0: placed joints
  0.015 mm, pitch rotations 1e-5 deg, bones 4e-12 deg. AFC-MF-03 dq vs
  linear: thickness P5 0.842 -> 0.865, worst edge 3.83 -> 3.65.
  Floor: planted soles within 4.75 cm (were -3..+49 cm), none below.
  No. 42 --skinning linear byte-identical to C4.
Failed checks, known limits and private evidence location
  Stretch mostly remains (P95 about 18 %): it is pose-driven at hips and
  shoulders. No. 42 slide unchanged (2.31 m/s): planted feet move 2.6 px
  vs the grass while the camera fits lines to 2.2 px; needs C6 and
  steadier camera tracking. No twist ground truth (needs data). Private:
  c5/ (exp, sk_*, mv_2124.png, no42_native, no42p_*, floor,
  floor_preview, no42_pitch_native.png).
Next single action, expected result and stop condition
  Codex reviews C4 and these fixes. Then C5. Stop for owner review
  before leaving Milestone 4.
```

### C4 checkpoint (Claude Code, 16 December 2026) • ready for review

```text
Owner approval and scope
  Owner: resolve the four C3 review findings, then C4 (native rotations
  on the 3D player, respecting its proportions). Both done. Stay inside
  Milestone 4; C5 next only after review.
Writer, reviewer and files claimed
  Writer Claude Code; reviewer Codex. New skeleton/RigProfile.h/.cpp and
  test_rig_profile.cpp; NativePose.h/.cpp (nativeRigProfile);
  PlayerModel.h/.cpp (poseRotations, rigProfile, stretch);
  SurfaceConstraints.h (stretch); kinetica_preview.cpp (native transfer,
  --mesh-views); PreviewRenderer.cpp (label); test_player_model.cpp;
  tools/rig/native.py (check_transfer), check_preview.py,
  compare_native.py, rig/skin.py, test_native_motion.py; docs.
Branch, last code commit, pending edits and any running process
  claude/m4-native-motion. C3 fixes bfe8170, 692ca46, a655b5e; C4
  5a71dfb RigProfile/RotationTransfer, 29022cd spanning bones, 78b21d0
  poseRotations, e665156 preview, 1b36719 checks. No process running.
Exact command, environment, exit status and strongest result
  Linux x86-64, 4 CPU cores, no GPU, Release. hm_tests 460 passed;
  63 Python passed (GEM-X venv). AFC-MF-03 2073-2169:
  kinetica_preview VIDEO OUT --motion motion.json --player-model
  player_rigged.glb --pose native --mesh-views on (exit 0, 13.7 s,
  224 MB; 4.7 s / 210 MB without views). check_preview --native exit 0:
  17 bones along GEM-X's to 1.4e-12 degrees; playback 0.00016 mm.
  compare_native: limb twist 0.0 degrees off native (C2 was up to 46).
  Feet median +2.0 cm vs GEM-X (C2 -7.5 cm). No. 42 replay
  byte-identical preview.mp4 and motion_record.json.
Failed checks, known limits and private evidence location
  Edge stretch is the same as C2 (median p95 18 %, worst edge 3.8x at
  2124): skin weights, for C7. Native playback is body-only; calibrated
  pitch playback not built. No ground truth for twist. World slide
  invalid on this crop. No. 42 slide unchanged (2.31 m/s).
  Private (owner's session scratch, not in Git): c3fix/ and c4/
  (native, c2, no42, review/{mesh_c2_vs_native,
  mesh_c2_vs_native_quarter, preview_native}.mp4, worst_frames.png).
Next single action, expected result and stop condition
  Codex reviews C4. Then C5: damped least-squares whole-body constraints
  (feet on the ground, reach) on top of the transferred rotations. Stop
  for owner review before leaving Milestone 4.
```

## Direct video reconstruction • verified

Owner correction: generate joint data with Kinetica from the source video.
Do not use the earlier hand-traced Arsenal preview as joint input.
The AFC-MF-03 target is the featured No. 8 in frames 2073–2169, 25 fps.
The original first pass wrote 97 person-box frames, 0 calibrated cameras
and failed at the pitch-lift requirement. The explicit body measurement
pass reproduced all 97 rows byte for byte and succeeded. See README.md
for the new one-command workflow. The first 30 Python checks passed.
Private CPU job and logs in /workspace/Kinetica-Direct. The workspace
stages the two registered large checkpoints sequentially for space.
Completed. Direct workflow change 592b963. See STATUS.md for results.
The private run used run.py to stage checkpoints, then deliver for the
checked replay and CSV export. Review Kinetica-08-joints.mp4 beside
motion.json and Kinetica-08-joint-data.zip. For the separate render,
observe.py extracted ball candidates and bash after used pose.py,
draw.py, render.py and comparison.py. No manual pose or ball keyframes.
The red kit number is adjusted in the separate renderer. Check the
turn and pass in Arsenal-08-engine-review.mp4, especially ball height,
boot motion and elbows. The estimated ball stays ground-level, so this
version cannot reproduce aerial motion. No training job is running.
Keep all media, model files and private derived tracks outside Git.

## Earlier handoff • C2 and the private training run

The owner asked for training after C2. Integration bbb3d1c, constraints
590fba0 and training scripts 7e88829 are on the working branch. Training
finished on CPU. No rental, weight upload, release or product integration.
The old intake and C1 entries below describe earlier states.

- Use /workspace/Kinetica-C2 for private reproduction. The reviewed
  sample crops are defined in samples.json and the split in selection.json.
  Sources are /dev/shm/kinetica-afc, with SHA-256 values in FOOTAGE.md.
  The MoveNet extraction used python3 with /tmp/env. Fit with
  ../GEM-X/venv/bin/python tools/train_joint_gaps.py from the repo using
  obs, selection.json and a fresh output directory under Kinetica-C2.
  The full command pattern is in README.md. The two runs in fit and
  repeat matched. Run audit.py in that folder with the same PyTorch
  interpreter to check masked predictions from the saved checkpoint.
- The private motion replay script replay.py uses the archived crop inputs from
  ../GEM-X/run/no42_motion.pt. This run reused ViTPose and image features.
  No fresh full image extraction for GEM-X. The pose model ran again.
  Compare c1/frames.jsonl and centred/frames.jsonl. The display follows
  the hips because the raw floor drifts. No world translation is inferred.
  The review videos are No42-C2-body.mp4, Kinetica-C2-3D.mp4 and
  Kinetica-C2-comparison.mp4. All 375 output frames decoded. The second
  and third videos show the assisted ball. Final test totals were 418
  C++ tests and 34 Python tests. See cpp2.log and recheck.log for the
  final C++ run and calibrated regression. Missing file errors during the
  refusal tests are expected.
- Claude should independently review the worst ankle errors, source
  coverage and assisted ball fit. Keep the 47-frame test shot frozen.
  The current examples overlap heavily. A new evaluation needs separate
  plays and hand labels for natural occlusions. Do not promote this
  three-coefficient pilot into runtime or infer a 3D improvement from it.
  The owner has not approved a later milestone. Keep the private weights,
  footage, crops and derived tracks out of Git.

## Stage C2 checkpoint

The implementation is ready for independent review. See STATUS.md for
the comparison including worse high-end slide and ball error. Replay
both modes with --rig c1 and --rig c2. Check the worst stance steps in
/workspace/Kinetica-C2/validate.py and the four assisted ball contacts.
The 161-frame body-only pass has no pitch or ball trajectory. The
107-frame comparison has an assisted ball and is private. The training experiment is separate.

## Body-only and C1 checkpoint

Ported Claude's ecda31b body-only path onto 085ce8e. Replayed the 161-frame
30 Hz private No. 42 crop from the saved tracking boxes and image features.
Verified crop and lens agreement before rerunning the temporal model with
static camera and SOMA on CPU. Self-fit median 5.3 px, P95 10.9 px. All
161 logged 22-joint inputs matched the upright source, with zero speed
or calibration records. This checks the rig input, not mesh accuracy.
Private replay harness and evidence in /workspace/Kinetica-C2. Keep the
older private calibrated 107-frame comparison separate. Claude can check
the hip-relative axis convention and floor drift independently.

## Earlier handoff to Claude Code • Arsenal footage

The owner resumed intake after `a46cb6e`. Use `codex/m4-fixed-rig`.
No jobs are running. No training, new inference, C2 implementation or
rental. Preserve the untracked `tools/unreal/` folder.

- The owner reports written permission from Arsenal FC for training on
  covered midfielders. See [FOOTAGE.md](FOOTAGE.md). The agreement itself
  was not inspected. Keep any permission document and all media private.
  Do not extend the scope to all visible players or assume distribution rights.
- Matched byte counts and SHA-256 for all three original MP4s. The private
  source map in `/workspace/Kinetica-AFC/sources.json` follows the owner's
  link order. Temporary files in `/dev/shm/kinetica-afc/{01,02,03}.mp4`
  may disappear on restart. Use the owner's private links if needed.
  The second file exceeds the Drive connector's 256 MiB limit. Its direct
  download matched Drive's hash. Stop before a login, charge or missing data.
  The three links allowed anyone with the link to read them at intake.
  The owner was notified. No sharing settings changed.
- All three files passed sample decoding. Inspected 12 evenly spaced
  images per file and nine short windows. See the private
  `Kinetica-Arsenal-review.csv` and `checks.json` under Kinetica-AFC.
  The CSV trims the two confirmed cuts. The JSON retains the original
  windows. These are candidates, without training labels. Confirm speed,
  coverage and duplicate match events before selecting examples.
- All three hashes were rechecked. FFmpeg decoded all 32,399 frames
  sequentially with no warnings. Use `02.resume.progress` and
  `01.resume.progress` with `03.progress`. The original `02.progress`
  was interrupted. The OpenCV seek warning on 03 did not recur in the
  sequential decode. Prefer decoding sequentially across cuts.
- The private folder `/workspace/Kinetica-AFC` contains `Arsenal-checks.json`,
  `timeline.json`, `Arsenal-review.jpg` and the original shortlist. To
  recheck the existing logs and packet times, run `python3 timeline.py`
  then `python3 finish.py` there. Both exited 0. All nine trimmed windows
  have consistent timestamps. This does not establish real-time playback.
- Next review is to confirm which midfielders are covered, check for
  slow motion and group multiple views of the same play together. Start
  with 01 at frames 4637–4687 for the view of the ball, player and circle.
  Keep the C1 review open. No training set or trained model exists from
  this intake.

## Previous C1 handoff to Claude Code

- Codex finished edits to the C1 player and preview files on `codex/m4-fixed-rig` from Stage B `6491a53`. The owner requested continuous handoffs. Fetch this branch for updates. No agent is running automatically.
- Integrated the rig tool, loader and preview changes from Claude's `45eaaad`, `84f3b66` and `ee323cf`. Kept Stage B camera, log reuse, workers and video flags. Use the owner's test GLB from `c69835b` privately. It cannot ship. No assets were copied into this branch.
- Linux build passed. Four loader and five Python rig tests passed. Replayed all 107 saved poses at historical scale 1.06587 on the 1.853 m rig. Across the 21 joint links the old median absolute length mismatch against rest is 5.76%, worst 23.49% on Hips to Spine. Maximum change within the clip is only 3.31 mm. Look for mesh distortion as well.
- Baseline commit `61dff34`. Commit `a65c249` implements rotation transfer via `preview::retarget`, using bind offsets for all 21 links and a longer baseline for spine bend. Nine C++ PlayerModel tests passed including two builds with different limb proportions. Max rest length mismatch below 1e-9% across 107 × 21 links. Largest joint displacement from the original target was 7.55 cm before ground placement.
- Median absolute change of mesh edges longer than 5 mm against rest fell from 8.82% to 0.78%. Worst edge rose from 176% to 201% on the shirt. This was the intermediate result before surface correction. The last pass used the existing four assisted touches with the new boot mesh. No new motion inference.
- Local frame 203 exposed a shirt edge between vertices 191 and 192 driven by opposite upper arms. Reweighting the auto-rig made outliers worse, so that experiment stays outside the repo. The new display mesh pass applies equal corrections to coincident seam copies. It leaves the rig, skin weights and source alone.
- Final median absolute edge change 0.79%, 95th percentile 15.25%, worst 79.60% on shorts. The worst shirt error is now 49.49%. Estimated local foot slide on the same 15 pairs got slightly worse at the median (0.616 to 0.645 m/s). No planted-foot lock yet. Claude should audit this when reviewing C1.
- Last code commit `9cc4574`. No jobs running. Codex checked 107 decoded frames in each private 1080p25 clip and visually inspected samples. See STATUS.md for the full results. Tested on Linux only. Commands below exited 0. An earlier attempt at `--reuse` correctly rejected a log already containing motion. Run directly as below.
- Private evidence in `/workspace/Kinetica-C1` includes `Kinetica-C1-comparison.mp4`, `Kinetica-C1-3D.mp4`, `frames.csv`, `mesh.log`, `validation.log` and `native-final`. Ignore the intermediate `initial-c1` and `native` runs. Private reproduction scripts are in that directory. Do not commit or redistribute any private inputs.
- Claude's next independent check is to inspect the worst waist deformation around local frames 202–203, the right hand at 177 and the 15 stance steps. Preserve the comparison pairs for C2/C3. No foot locks, new weights, paid runs or later milestone work. Wait for the owner's review.

### Reproduce the C1 tests on the original host

From the checkout with the original authorised inputs and a fresh output path, run

```bash
source /tmp/env
cmake --build build --target kinetica_preview hm_tests -j2
build/bin/hm_tests
python3 -m unittest tools/test_kinetica_gemx.py tools/test_native_motion.py tools/test_rig_player_model.py
O=../Kinetica-C1/native-review
build/bin/kinetica_preview ../scratch/match.mp4 "$O" --camera lines --motion ../Kinetica-Speed/motion.json --player-model ../Kinetica-C1/assets/player_model/player_rigged.glb --workers 2
python3 tools/check_preview.py "$O"
cmp ../Kinetica-A/cpu16/motion_record.json "$O/motion_record.json"
```

For the separate 107-frame comparison, the private harness reads
`../Kinetica-Relay/private-42/motion.json` and `../Kinetica-A/legacy/track.json`.
The original workspace uses an external test rig with SHA-256
`cbe6eaa58dca62485c7465436e3378a541571de072a9d2d53f95fa89ae91e5a4`.
The two releases of PlayerModel::pose used identical inputs. Use the
old output at `61dff34` for the comparison and the new output at
`9cc4574`. Local scratch caches under /dev/shm are temporary.

## Prior Stage B checkpoint

- Use `codex/m4-shot-camera` from `codex/m4-motion-audit` and the pushed `codex/m4-coordination` at `0cb3847`. The pre-upgrade baseline is `55469e8` on `codex/m4-red-rig`. Record the full current commit with `git rev-parse HEAD`. The dated branch notes in earlier handoffs describe earlier snapshots.
- At handoff, GitHub main and `claude/start-claude-md-i15Nu` pointed to `7b093b7`. That history diverges at `69e3979`. The bundle preserves it as `reference/main-7b093b7`. Check `git log --left-right --cherry-mark --oneline 7b093b7...HEAD` before any future integration. Two changes have equivalents on both sides. Compare the other preview, camera, speed and GEM-X changes independently. Keep both histories intact.
- The older planning bundle starts from the coordination branch. Use the latest camera branch for work. A bundle clone's origin is a file. No automatic push, paid job, new login or background agent is set up. In the original workspace leave the separate untracked `tools/unreal/` directory alone. The kit excludes it.
- **Audit at 0cb3847.** The Python writer saves all 77 camera positions but drops decoder timestamps, 2D scores and SOMA pose parameters. The C++ reader keeps positions and contacts, ignores model metadata and timestamps and silently labels any unexpected box source as interpolated. The lifter transforms all joints on calibrated frames. The preview logs only the selected 22. The red rig uses all 77 as input and exports 22 by design. Its name check covers only 29. Ball samples omit the position before contact fitting.
- The interim camera accepted 122 frames but lost one old frame and reduced the number of player poses on shared frames. Jointly fitting the physical camera to pitch markings before tracking recovered all 57 old frames and added 64. The final camera accepted 121/134 including the kick. The worst synthetic grid error fell from 0.671 to 0.156 m.
- The preview defaults to `--camera grass`. Use `--camera lines` for old motion files whose cameras must match exactly. The JSONL marks each source and gap.
- Linux passed 400 C++ tests and 21 Python tests. Evidence is private under `/workspace/Kinetica-B`. Use `final/`, not the superseded `preview/`.
- Camera code is at `8861365`. The review script and measurements follow in this checkpoint. No jobs are running. Codex checked the video and numbers. Independent review is pending.
- Run `source /tmp/env` on the original Linux host. Use OpenCV 4.10 with video support. Both `build/bin/hm_tests` and `python3 -m unittest tools/test_kinetica_gemx.py tools/test_native_motion.py` exited 0. See the [camera commands](README.md#stage-b-camera-checks) for the private rerun. The kit here is `/workspace/Kinetica-Relay/private-42`.
- **Next action for Claude Code** — reproduce the 50 common pairs in `paired.json` and review `No42-Stage-B.mp4` at 140, 210 and 235. Expect median grass movement error to fall from 3.17 to 0.46 px. Check the higher median joint projection error and the two holdout marking regressions in STATUS.md. Stop for owner review before Stage C. Do not combine the old GEM-X estimates with new cameras as fresh motion.
- Stop before charges, logins or missing data. No new weights. The existing licence questions in MODELS.md remain open. Keep all private files outside Git. Milestone 4 awaits review. Leave tracking across players, Unreal, Blender and later milestones alone.

## Which data to trust

Use the private No. 42 kit only in the owner's authorised workspace. The red shirt is the preview character. The player in the footage wears sky blue. The source is 25 fps, 1920 × 1080. Add 91400 to local frame IDs. The original preview starts at local 113 and ends at 246 inclusive. Seed `163:493,548`. Local 113–219 correspond to match 91513–91619. The last 27 frames had no supported Stage A camera and have no saved body. Stage B now has a camera on 15 of those frames.

| Saved evidence | Limits |
|---|---|
| motion.json, 107 frames × 77 camera-space positions | 57 directly calibrated frames, 50 with interpolated camera input. Pitch placement is supported on 57. No original native pose rotations or per-joint confidence in this file. |
| reference/Play.glb and Red.glb | The 22-joint local playback uses grass motion and grounds the lowest boot. It cannot demonstrate a real jump or correct absolute pitch travel. |
| ball-labels.json and reference/track.json | Manual seeds and four touch hints. Assumed upward launch speed of 3.1 m/s. Fitted pixel error is internal agreement. |
| reference/RTX-results.json and STATUS.md | Previous run measured 2.35 m/s median foot slide on 15 samples. This is a defect. The 2.46 px projection result compares to the model's own observations. |

The kit omits weights, the full match, raw model caches and the corresponding RTX preview frame log. Do not substitute a CPU frame log or a short speed-test motion file. The full camera survey and new ground-truth checks require separate inputs. Confirm rights before any distribution. Keep the match link private and revoke public link sharing when no longer needed.

## Offline baseline check

Use a fresh directory with the checkout and `private-42` side by side. From the checkout in Bash, with Python, NumPy, SciPy and OpenCV available, run the following. Use a new output directory for each run. On systems with shasum use `shasum -a 256 -c SHA256SUMS`.

```bash
set -e
git status --short --branch
git rev-parse HEAD
(cd ../private-42 && sha256sum -c SHA256SUMS)
python3 -m unittest tools/test_kinetica_gemx.py
python3 tools/check_rig.py ../private-42/motion.json ../private-42/reference
python3 tools/fit_player.py ../private-42/motion.json ../out/red-baseline \
  --video ../private-42/no42-source.mp4 --ball ../private-42/ball-labels.json --scale 1.06587
python3 tools/check_rig.py ../private-42/motion.json ../out/red-baseline
cmp ../private-42/reference/Red.glb ../out/red-baseline/Red.glb
cmp ../private-42/reference/Play.glb ../out/red-baseline/Play.glb
```

Expected reference check — 13 Python tests, 107 frames, 22 exported joints and 107 ball positions. The saved joint round-trip maximum was about 6.65 × 10⁻⁸ m. If bytes differ on another platform, preserve the outputs and compare decoded data, timestamps and errors before drawing conclusions. This checks repeatability only. Never use a round trip as evidence that the player moved correctly.

## Repeat Stage A

From the checkout with a Release build as in README.md, use a fresh output
directory. In the original workspace set P to ../Kinetica-Relay/private-42.
The original host uses `source /tmp/env` for dependencies. The commands
below assume the portable private folder next to the checkout.

```bash
set -e
P=../private-42
O=../out/stage-a
mkdir -p "$O"
cmake --build build --target kinetica_preview hm_tests -j2
build/bin/hm_tests
python3 -m unittest tools/test_kinetica_gemx.py tools/test_native_motion.py
build/bin/kinetica_preview --place-only "$P/motion.json" "$O/motion_record.json"
python3 tools/fit_player.py "$O/motion_record.json" "$O/new" --video "$P/no42-source.mp4" --ball "$P/ball-labels.json"
python3 tools/check_rig.py "$O/motion_record.json" "$O/new"
python3 tools/review_motion.py "$P/no42-source.mp4" "$O/motion_record.json" "$O/new/track.json" "$O/review.mp4"
```

All commands passed on this Linux host with the two registered preview
weights already present for the C++ suite. The offline placement and rig
replay require no models. The earlier private kit still contains the
original reference only. The latest private review and record are in
`/workspace/Kinetica-A` on this host. No video or weights belong in Git.

## Handing over mid-task

Use one writer per task. Before editing, record who owns the files, agreed scope, branch and starting commit. The other agent can review a separate checkout. If taking over, first confirm the previous writer stopped. Check status and diffs before switching. Keep any unrelated work intact.

Update this checkpoint after each small tested commit, before a long run and at 15% remaining if shown. Credit meters may be unavailable. A new session needs the most recent saved checkpoint. It has no access to unsaved chat or edits on another machine. Use this block for each update.

```text
Owner approval and scope
Writer, reviewer and files claimed
Branch, last code commit, pending edits and any running process
Exact command, environment, exit status and strongest result
Failed checks, known limits and private evidence location
Next single action, expected result and stop condition
```

Commit only the intended source or documentation. Record the code SHA in the following checkpoint commit. For a separate machine, inspect the outgoing changes and use a new private bundle after each handoff. Run from the active branch after committing the checkpoint.

```bash
git status --short --branch
git log -1 --oneline
git bundle create ../Kinetica-next.bundle "$(git branch --show-current)"
git bundle verify ../Kinetica-next.bundle
git bundle list-heads ../Kinetica-next.bundle
```

Give the owner the latest bundle and branch name. Clone it into a new directory with `git clone -b BRANCH ../Kinetica-next.bundle Kinetica-resume` using the listed branch and actual bundle path. Keep the original reference bundle for the separate upstream history. Share no private recordings or weights via Git. The owner must start the next agent if the sessions are separate.
