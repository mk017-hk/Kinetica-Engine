# Kinetica Engine handoff for Claude

**Read [HANDOFF.md](HANDOFF.md) in full first.** For the latest Milestone 4 checkpoint and joint work plan, see [NEXT.md](NEXT.md) and [M4_PLAN.md](M4_PLAN.md). The older branch notes below are historical. The owner has authorised the Milestone 4 upgrade. See NEXT.md for progress.

Updated 14 December 2026. Read HANDOFF.md in full before doing anything.
That file is the original milestone brief. Its binding rules still apply.
Read STATUS.md for current measurements and README.md for commands.

**Since this handoff:** `claude/start-claude-md-i15Nu` carries this work
plus the GEM-X 3D body stage, which the owner asked for. GEMX_HANDOFF.md
has its state, measured defects and next steps.

**Pause for owner review.** The owner authorised both Milestone 4 priorities.
Do not start Milestone 3, 5, 6 or Phase 3. The two review clips and the
calibration comparison are ready. The owner has yet to approve the result.

## Source and evidence

- Repository `mk017-hk/Kinetica-Engine`, branch `codex/m4-pitch-preview`.
  The starting point is `a64371b` on `claude/start-claude-md-i15Nu`, the
  commit containing the supplied handoff and GroundLifter. The initial
  workspace branch `work` was at `928a1f7`. Leave it alone. Local commits
  are available in the Git bundle. No push, merge or PR was requested.
- In the original cloud workspace the repo is `/workspace/Kinetica-Engine`,
  evidence is in `/workspace/Kinetica-M4`, and the owner's 25 fps broadcast
  is `/workspace/scratch/match.mp4`. These machine paths may expire.
- In a fresh workspace use the portable bundle supplied with this handoff.
  The branch contains no video or model weights. Never add them to Git.
  Use only the authorised match in FOOTAGE.md and keep its extracts private.

```sh
git clone -b codex/m4-pitch-preview kinetica-m4.bundle Kinetica-Engine
cd Kinetica-Engine
```

## What changed

- Kinetica is now used across source paths, build targets, includes and
  documentation. Original MIT attribution is preserved. Phase 3 changes
  are mechanical naming updates only.
- In `kinetica/src/pitch/LineCorrespondences.cpp`, pairs of lines propose
  two vanishing directions. Labelling four lines solves a planar mapping.
  Equal-length perpendicular camera axes constrain focal length. At
  midfield the halfway line and centre ellipse provide an alternate solve.
  CameraBounds prunes impossible candidates. PitchCalibrator scores the
  surviving hypotheses, refines four diverse ones and tries another if
  the best one fails the gates. Keep the original segment support, smooth
  trimmed mean, two-direction checks and refusal reasons. The obsolete
  grid-search knobs have been removed from CalibratorConfig.
- ShotCamera tests frame change and verifies each continuation. A hard cut
  or failed continuation causes a new solve. The preview forgets local IDs
  and speed history when continuity breaks. Similar green shots or gradual
  transitions can slip past the thumbnail test.
- `kinetica/tools/kinetica_preview.cpp` and PreviewRenderer produce actual
  GroundLifter poses, an annotated broadcast, oblique skeleton, overhead
  pitch and JSONL. Positions are metres and speeds are m/s. Local IDs only
  identify people within a continuous solve. No interpolated gaps.
- `tools/download_models.py` pins Apache-2.0 YOLOX-s COCO and MoveNet
  Thunder COCO/Google Active. See MODELS.md for source details and limits.
  Active is an internal dataset that cannot be independently audited here.
  Do not use body7, Ultralytics, setup_models.py or old training pipelines.
  Never assume a licence to redistribute the training footage.

## Reproduce privately if requested

Use the README instructions to build with ONNX Runtime and obtain the
registered weights. The original cloud session uses `source /tmp/env`
to locate its local dependencies. Run from the repository root. Use
fresh output paths. Ask the owner before any login, payment or missing data.

```sh
python3 tools/download_models.py --verify
./build/bin/hm_tests
./build/bin/kinetica_preview match.mp4 milestone4_evidence/play --start 96004 --frames 100
./build/bin/kinetica_preview match.mp4 milestone4_evidence/cut --start 3902 --frames 30
python3 tools/check_preview.py milestone4_evidence/play
python3 tools/check_preview.py milestone4_evidence/cut
python3 tools/benchmark_pitch.py match.mp4 /path/to/original/kinetica_pitch ./build/bin/kinetica_pitch milestone4_evidence/paired
```

For the baseline build only the pitch tool at `a64371b` in a separate
checkout using its own source directory. No baseline weights are needed.
The test case `Calibration.AFullSearchRecoversPannedViewsAndNeverLiesWhenItFails`
contains the simulated sweep. The CLI writes MPEG-4 Part 2. The review
copies are H.264 encodes with the same frame rate and dimensions.

## Results and caveats for review

- 377 tests passed on Linux x86-64 CPU. Apple Silicon, CoreML and Windows
  remain unverified.
- Original vs current on 150 identical frames without tracking, **3 vs 14**.
  All 14 were new. Three original acceptances were lost at frames 8727,
  41699 and 74670. Inspect original-review.jpg, calibration-review.jpg and
  comparison.csv. The 8/150 historical result used unspecified samples.
  Absolute real-world position error is unknown. One accepted view
  includes a replay graphic. 136 samples were refused.
- Synthetic grid within 2 m, **11/18 vs 18/18**. Worst grid error among
  accepted views fell from 3.00 m to 1.01 m. See synthetic.csv. A prior
  zoom-refusal test now asserts accuracy at the original zoom. A tighter
  zoom checks that too little evidence still triggers refusal.
- preview.mp4 has 100 consecutive frames, 990 poses, 925 speed estimates
  and local P3 throughout. Median worst reprojection error is 0.434 px.
  cut.mp4 has a reset at source frame 3918. The 14 uncalibrated frames
  have no skeletons. See frames.jsonl, cut-frames.jsonl and the check logs.
- The lowest accepted ankle is on the ground in every lift. GroundLifter
  assumes a camera-facing vertical body plane. Limb depth, slip-free foot
  locking across frames, airborne motion and stable long-term IDs are
  unproven. The full-match exporter still requires a missing depth model.
  Do not represent this as game-ready or Unreal animation.
