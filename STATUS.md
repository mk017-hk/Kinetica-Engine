# Kinetica Engine status

Updated 14 December 2026. Milestone 4 is ready for owner review. The owner
selected this work before Milestone 3. Stop at the review.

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

## Speed

Measured 14 December 2026 on the 4-core Linux x86-64 CPU (no GPU) with the
registered match. Nothing was traded for speed: every output below is
byte-identical to the code before the speed-up.

| Run | Before | Now |
|---|---:|---:|
| Preview, 50 frames from 91513 (two runs each, back to back) | 48.3 s, 48.5 s | 19.1 s, 19.5 s |
| Preview with `--motion`, frames 91513–91619 | not re-timed | 46.5 s |
| GEM-X stage, number 42, 107 frames | — | 5 min 4 s |

- The preview does the same work as before but spreads it over all four
  cores: the person detector and pose model use every core, the pitch
  camera search and the shaded body are split across cores, and each frame
  is drawn and encoded while the next is measured. The line finder also
  stopped repeating work. frames.jsonl and preview.mp4 are byte-identical.
- Every preview run ends with a time line. Per frame now: reading 3 ms,
  pitch camera 211–215 ms, people 95–96 ms, joints 49–52 ms, drawing
  114–122 ms in the background, encoding 13 ms; 370–378 ms in all. The
  pitch camera is now the largest stage.
- GEM-X prints the time of each step: 2D keypoints 3 min 7 s, body features
  1 min 48 s, everything else 11 s. The two networks already keep 3.7–3.8
  of the 4 cores busy, so a CPU cannot make GEM-X much faster without
  changing its numbers. A GPU should (`--device cuda`), but no GPU run has
  been tried. The earlier 10 min 34 s was measured while C++ builds shared
  the same four cores; motion.json is byte-identical between the two runs.
- Speeds on Apple Silicon and Windows have not been measured.

## Build and outstanding work

- Linux x86-64 CPU, GCC 14.2, OpenCV 4.10 and ONNX Runtime 1.20.1. The
  Release suite passed 377 tests with both registered weights present.
  With the GEM-X work (GCC 13.3, OpenCV 4.6, Release) it passes 399,
  including 19 for reading and placing GEM-X's body and 4 for refusing bad
  player-model files; the GEM-X stage passes its 12 Python tests
  (`python3 -m unittest tools/test_kinetica_gemx.py`) and the rigging tool
  its 5 (`tools/test_rig_player_model.py`).
- Body-only mode (`kinetica_gemx.py --body-only`): for shots where no pitch
  camera can be worked out. First real run: a private licensed close-up
  (97 frames, 1080p, a midfielder receiving, turning and passing) where the
  normal path refused 96 of 97 frames for too few pitch lines. Body-only
  ran in 11 min 04 s on 4 CPU cores; 2D fit median 12.4 px (p95 29.5);
  rest height 1.70 m; the preview drew all 97 frames in under 6 s with the
  player model. Not measured: position, speed and foot sliding. The lens
  is assumed and "up" is GEM-X's estimate; the lowest foot's height varies
  by 43.5 cm across the clip (`floor_disagreement_cm`), so the floor is
  only roughly right. The footage is not in the repository.
- Player model (`--player-model`): a user-supplied textured character,
  rigged by `tools/rig_player_model.py`, can replace the rounded body in the
  3D player view. On the number 42 clip (frames 91513-91619 with the GEM-X
  motion) every posed joint lands on its measured joint (0 mm error in the
  scratch check), and drawing fell from about 115 ms to 51 ms a frame.
  The rig's joints come from SOMA proportions plus the mesh's own shape and
  were checked by eye in test poses (arms raised, kick, run, bend, twist),
  not against a hand-made rig. The model's look is not measured.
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
  - The GEM-X stage takes 5 min 4 s on its own (see Speed below). It
    decoded exactly the frames the preview saw: all 107 decoder timestamps
    are identical, and the thumbnails match best with no frame shift.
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
