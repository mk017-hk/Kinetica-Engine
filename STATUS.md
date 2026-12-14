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

## Build and outstanding work

- Linux x86-64 CPU, GCC 14.2, OpenCV 4.10 and ONNX Runtime 1.20.1. The
  Release suite passed 377 tests with both registered weights present.
  Tests on Apple Silicon, CoreML and Windows remain outstanding.
- The preview has four views: broadcast, 3D skeleton, 3D player and overhead
  (1920x1080). The 3D player is a shaded body of rounded segments drawn around
  the lifted joints, with shirt, shorts and sock colours sampled from the frame.
  Its thickness, head size and boots are display choices, not measurements;
  boots point straight down because COCO-17 has no toe point. A limb appears
  only where the skeleton view also draws it.
- A trial of NVIDIA GEM-X (single-camera 3D body motion) on shirt number 42
  ran on CPU: its joints match the player in the footage (median 5.3 px in
  the 720 px crop) and show real 3D articulation, but foot sliding and world
  position are not solved. See GEMX_HANDOFF.md. It is not part of the
  pipeline; the owner has not yet reviewed it.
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
