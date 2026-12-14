# Kinetica Engine — Handoff

**Written:** 2026-12-14
**Branch:** `claude/start-claude-md-i15Nu` (all work pushed; no PR opened)
**Repo:** github.com/mk017-hk/Kinetica-Engine

This is a handoff to whoever picks the work up next. It is written to be read
cold. Read "Binding rules" before touching anything — several of them have
already been violated once in this codebase and the fixes are recent.

---

## 1. The goal

One command takes a 30–60 second football clip and outputs a library of
per-player animation clips sorted by motion type (walk, jog, sprint, turn,
pass, shot, tackle, jump…). Every clip imports into Unreal Engine 5.8 and
plays on the UE5 Mannequin without foot sliding, jitter or popping.

## 2. Binding rules (from the project owner, non-negotiable)

- **No fake progress.** Nothing in the main path may quietly return empty or
  synthetic results. If a model is missing, stop with a clear error. Every
  "done" needs a test or a real run that can be repeated.
- **Licences:** only code and weights shippable in a commercial game. **Do not
  use Ultralytics YOLO (AGPL-3.0).** Prefer permissive: RTMDet/YOLOX + RTMPose.
  Check what data each set of weights was trained on. Record source, licence
  and training data for every model in `MODELS.md`.
- **Never commit video or model weights.** A script downloads/exports models;
  everything else is gitignored.
- **Rename HyperMotion → Kinetica everywhere.** (HyperMotion is EA's name for
  FC's animation tech.) *Still outstanding: ~154 files, ~540 occurrences.*
- Must run on **Apple Silicon Mac mini** (CPU, CoreML where available) and on
  **Windows**. GPU optional.
- **Leave Phase 3 alone** (diffusion generation, style transfer, Studio GUI).
- **Stop and ask** before anything that costs money, needs a login, or needs
  data we don't have.
- **Explain in plain English.** The owner is new to C++ and ML.
- **Footage:** only video we have the right to use.
- Work on a branch in small commits. Keep `README.md` and `STATUS.md` matching
  reality at every milestone.
- **After each milestone: stop, show evidence, wait for the owner's OK.**

## 3. Milestones

| # | Milestone | State |
|---|---|---|
| 1 | Audit | ✅ done, approved |
| 2 | Players and poses on real video | ✅ done, presented |
| 3 | Tracking — stable IDs through 10 s, <5% ID switches | ❌ **not started** |
| 4 | Pitch and 3D — camera from markings every frame; lift poses to 3D with planted feet locked to ground | 🟡 **in progress — see §5** |
| 5 | Unreal export — 22-joint → UE5 Mannequin, FBX, one clip playing in Unreal | ❌ not started |
| 6 | Full run — `kinetica_analyse_match` → sorted library + quality report | ❌ not started |

The owner chose to do **4 before 3**.

---

## 4. Build and run

```bash
cd /home/user/Kinetica-Engine
cmake -S hypermotion -B build -DHM_BUILD_TESTS=ON
cmake --build build -j$(nproc)
./build/bin/hm_tests          # 373 tests, 372 pass, 1 skipped (needs real model)
```

The one skipped test (`MilestoneTwoRealModel.DetectsPeopleWhenModelPresent`)
runs only when ONNX model files are present. That is correct behaviour.

Tools in `build/bin/`:
- `kinetica_overlay` — detection + 2D pose overlay on real video (Milestone 2
  evidence tool). `--stride N` surveys long footage cheaply.
- `kinetica_pitch` — pitch line detection + camera calibration, writes
  annotated frames and a summary. `--calibrate` turns calibration on.
- `kinetica_analyse_match` — the full pipeline. **Currently cannot produce 3D:
  it wants a depth model we do not have.** See §6.

Footage and models are **not** in the repo. The test match used during
development was a 97-minute 1920×1080 **25 fps** clip the owner has written
permission for; it lived in a scratchpad directory that no longer persists.
See `FOOTAGE.md`.

---

## 5. What was just built (Milestone 4)

### 5a. Pitch geometry and calibration — working but unreliable

New module `hypermotion/{include/HyperMotion,src}/pitch/`:

| File | What it does |
|---|---|
| `PitchModel.*` | IFAB Law 1 pitch in metres. 35 landmarks, 17 segments, 7 arcs. Origin at the centre mark, +X along the length, +Y across, +Z up. |
| `Homography.*` | 3×3 planar transform, double precision. Normalised DLT + RANSAC (`fitHomographyRansac`, fixed seed → deterministic). |
| `PitchLineDetector.*` | Finds white markings. Key rule: a marking must have **grass on both sides** — this is what stops players' white kit being detected as lines. |
| `CameraPose.*` | Physical camera (position, pan/tilt/roll, focal). `pitchToImage`/`imageToPitch`, `horizonY`, and new `rayThroughPixel`/`projectPoint`. |
| `PitchCalibrator.*` | Fits the camera to the detected markings. |
| `PlayerPositions.*` | Ground contact → pitch metres; `PlayerTrackStore` gives speed in m/s and distance covered. |
| `GroundLifter.*` | **New.** 2D pose → 3D in world metres (see 5b). |

**A recent and important fix** (commit `647f881`): calibration used to score
only one direction — "do the lines I predict land on white paint?" On a pitch
covered in white paint that question cannot separate a right camera from a
lucky one, and it punishes a right camera for every marking the detector never
found. Result: correct views rejected *and* wrong views accepted.

It now also scores the other direction: take the lines actually detected, put
them on the grass with the candidate camera, and measure how far each is from
a real pitch marking. The pitch does not move, so a "distance to nearest
marking" grid in metres is precomputed once and reused for every candidate —
that is what makes the term cheap enough to run inside the search.

Three traps found while building it, all now fixed and tested — **do not
undo these**:

1. **Score against detected *segments*, not the marking mask.** The mask is a
   ridge filter; shirt numbers, white socks, the scoreboard and the
   broadcaster's logo all survive into it. Measured against the raw mask, a
   camera sitting exactly on the halfway line explained **48%** of it.
2. **Merging collinear fragments was inventing lines.** The top of the centre
   circle and the tops of both penalty arcs are nearly collinear, so they
   merged into a full-width "line" lying on grass. Two such phantoms were
   **40% of all detected line length**. Fixed by `minSupportRatio` in
   `LineDetectorConfig`: a merge whose fragments don't cover the span it
   claims is refused.
3. **Drive the search cost with a distance, not a pass/fail count.** The
   explained *fraction* is a staircase; a local descent on a staircase stalls
   on the first tread. Weighted heavily it cost 3.4 m of accuracy. The
   fraction is now a gate only; the smooth trimmed-mean distance drives the
   cost.

**Measured results — be honest about these:**

- Synthetic render, known camera: the true camera scores 99% of markings
  explained at 0.58 px. The search recovers it to **0.50 m anywhere on the
  pitch**.
- **Real match, 150 frames sampled across 97 minutes: 8 calibrated (5.3%).**
  Up from 5 (3.3%) before the fix, and — the part that matters — the 8 are
  trustworthy. Six were verified by eye; all correct. Before the fix the
  successes could not be trusted.

### 5b. `GroundLifter` — the real 3D lift

**How it works.** A pixel does not determine a 3D point, it determines a ray.
The missing constraint comes from the one thing always true in football: the
player is standing on the grass, and calibration knows exactly where the grass
is. So the ground contact maps to an exact (X, Y) on the pitch, the body is
taken to occupy the vertical plane standing on that point and facing the
camera, and every joint's ray is intersected with that plane.

**What it gets right:** where the player is; how tall they are and how long
their limbs are, in true metres; and planted feet exactly on the grass.

**What it does not recover:** depth *within* the body. An arm reaching towards
the camera is placed in the body plane, not in front of it. That needs a
trained lifting model. **It does not guess** — there is a test
(`Lifting.DepthWithinTheBodyIsNotRecoveredAndIsNotInvented`) that pins this so
nobody later mistakes it for measured depth.

**Validated** in `tests/test_ground_lifter.cpp` (21 tests) by building a player
whose every joint is at a known place in metres, photographing them with a
known camera, handing the lifter nothing but pixels, and comparing:
- every joint recovered to **< 3 cm**
- height recovered to **± 4 cm** and **constant with range** (a player 20 m
  away and one 70 m away come out the same size)
- lifted pose reprojects onto its own pixels to **< 2 px**
- a 3.1 m player, or a wrong calibration, is **refused** with a reason

There is **no mode that runs without a calibration**. Without one there is no
ground plane, no scale, and nothing to lift against.

### 5c. The fake lift is gone

`DepthLifter::geometricFallback` was fabricating data. It returned a flat copy
of the 2D pose scaled by torso length, with depth = a constant plus a straight
multiple of the joint's image height. One line read
`bbox.height / std::max(1.0f, bbox.height)` — always exactly 1.0 — and then
discarded the result. Nothing in it looked at anything carrying depth.

It ran **by default** whenever no model was loaded, and downstream there was no
way to tell its output from a measurement. It has been deleted. `DepthLifter`
now refuses with a clear error and points at `GroundLifter`.
`DepthLifterConfig::useGeometricFallback` is kept so old config files still
load, defaults to `false`, and does nothing.

---

## 6. The blocker, and what to do about it

**Calibration succeeds on ~5% of real broadcast frames. The scoring is now
sound; the search is not.**

Swept across panning angles on *noise-free synthetic* renders:

> 0° works · 3° fails · 6° works · 11° fails · 14° works · 20° fails · 26° works

That is not a capability edge, it is a lottery. The search tries a grid of
camera parameters then polishes the best few, so a view is solved when a grid
point happens to land in the right basin. **Raising `refineCandidates` from 24
to 48 to 96 produced bit-identical results** — more depth does not help,
because the ranking picks the same winner. More *grid diversity* does.

### Recommended fix (not yet started)

Replace blind parameter search with **correspondence-based solving**:

1. Group detected segments by vanishing point into "along the pitch" and
   "across the pitch" families.
2. Enumerate assignments of detected lines to model lines. The model has few
   candidates: along-pitch lines at Y ∈ {±34, ±20.16, ±9.16}, across-pitch at
   X ∈ {±52.5, ±47, ±36, 0}.
3. Each 4-line assignment solves a homography in closed form (lines transform
   by Hᵀ inverse). Score with the existing distance field; prune hard on
   `CameraBounds` first — it kills most hypotheses cheaply.
4. Polish the survivor with the existing `descend()`/`polish()`.

The pieces already exist (`PitchLineDetector`, `Homography::fromCorrespondences`,
`fitHomographyRansac`, the metric distance field). What is missing is the
line-labelling step.

**Alternative the owner may prefer:** accept ~5% and proceed. 5% of 97 minutes
is still ~5 minutes of metrically solved football, which may be enough to prove
the pipeline end to end. **This is a scope decision — ask, don't assume.**

### Also needed for Milestone 4 to be complete

- **Shot-cut detection.** A survey found **196 separate populated stretches,
  longest 75 s** — the camera cuts constantly. A homography cannot be
  propagated across a cut, so cut detection is a prerequisite for tracking a
  camera through a clip. `PitchCalibrator::track()` exists and correctly fails
  across a cut rather than drifting; something must notice and trigger a full
  re-search.
- **Wire it together**: a tool that takes a clip and emits per-frame,
  per-player positions in metres and speeds in m/s with a side-by-side
  broadcast overlay + plan view as evidence.

---

## 7. Other known issues (found, not yet fixed)

- **`PlayerIDManager::maxPlayers = 22`** (`include/HyperMotion/tracking/PlayerIDManager.h:26`).
  Once 22 live identities exist the tracker refuses every new tracklet. On the
  real match this produced 141 distinct IDs with the log full of
  `Max players reached, ignoring new tracklet`. Blocks Milestone 3.
- **Detector is too small for metric work.** YOLOX-tiny at 416 px peaked at 19
  detections in a wide shot, which is too few. Metric work needs YOLOX-s or -m
  at 640 (~3× cost).
- **Licence cleanup outstanding:** delete `training/scripts/setup_models.py`
  (uses Ultralytics, AGPL-3.0) and rewrite `ml/dataset_builder/pose_detector.py`
  and `ml/gameplay_learning/pipeline.py`.
- **RTMPose checkpoint** is Apache-2.0 but trained on research-only datasets
  (body7). Must be replaced before shipping. See `MODELS.md`.
- **HyperMotion → Kinetica rename** not done.
- **Apple Silicon / Windows unverified** — all development was on x86_64 Linux.

### Footage notes
- The CC0 Belmont clip is a shared high-school field with **American football
  yard lines painted over the soccer pitch**, plus floodlight poles, a running
  track and parked cars. `kinetica_pitch` rejects it (21% grass). For
  calibration the Premier League footage is far *cleaner*.
- Broadcast profile of the test match: 1.0% empty, 21.9% close-up (1–3
  people), 20.1% thin (4–7), 56.6% usable wide shot (8–17), 0.3% crowded.
  **22.9% of the match has ≤3 people visible.**

---

## 8. There is no 3D animation output yet

To be unambiguous: **no animation clips have been produced from footage.**
`GroundLifter` is built and validated on synthetic data with known ground
truth, but it has not yet been run over a real clip.

Remaining chain to a first viewable animation:

1. Run detection + 2D pose over a clip (works today — `kinetica_overlay`).
2. Calibrate each frame (works on ~5% of frames; needs §6).
3. Lift each player per frame with `GroundLifter` (built, **not yet wired into
   any tool**).
4. Associate players across frames so a clip is one player (Milestone 3 —
   **not started**; blocked by the `maxPlayers = 22` bug).
5. Map COCO-17 → the 22-joint skeleton (`skeleton/` module exists, unverified
   on real lifted data).
6. Smooth (`signal/` module exists: outlier, Savitzky-Golay, Butterworth,
   quaternion smoothing, foot contact).
7. Export BVH/JSON (`export/` module exists) → then FBX for Unreal
   (Milestone 5, not started).

**Shortest honest path to something viewable:** steps 1→3 plus a simple
stick-figure renderer of the lifted 3D joints. That skips tracking and
retargeting and would show real metric 3D poses from real footage, which is
genuinely the Milestone 4 deliverable. It is a few hours of work, not days.

---

## 9. Commit history on this branch

```
<latest>  feat(pitch): lift poses to 3D against the calibrated ground plane
647f881   fix(pitch): judge a camera by the markings it fails to explain
722d07f   feat(pitch): player positions in metres and speeds in m/s
c23ab40   feat(pitch): fit the broadcast camera from the markings
8ad7394   feat(pitch): find pitch markings in a broadcast frame
fb79620   feat(pitch): standard pitch model and planar homography
6c87e5f   perf(tools): decode only sampled frames; register match footage
883af72   feat(tools): survey long matches and extract representative segments
f4687a5   docs: record Milestone 2 results, model provenance and licensing
255946f   feat(tools): kinetica_overlay + permissive model downloader
ad0dbb6   feat(pose): real detector/pose inference via ONNX Runtime
43ea54b   docs: add MODELS.md, drop AGPL dependency, align docs with audit
10b0573   fix: report what is actually loaded, not what is possible
```

## 10. Working habits that paid off here

- **Measure before fixing.** The 3.3% number and the per-frame failure tally
  are what located the real bug; two plausible theories about it were wrong
  and the pictures settled it.
- **Draw the failure.** Colouring each detected pixel by whether the model
  explained it turned a week-long guess into a five-minute diagnosis — the
  "unexplained markings" were players' kit and the league logo.
- **Prefer a test that states a limit over a test that is quietly tuned to
  pass.** `AFullSearchRecoversPannedViewsAndNeverLiesWhenItFails` asserts
  soundness plus a hit-rate floor, instead of pinning one lucky pan angle.
- Tests here are written as sentences and explain *why* the failure mode
  matters. Keep that; several comments encode expensive lessons.
