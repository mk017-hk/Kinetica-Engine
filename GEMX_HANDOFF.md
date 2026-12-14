# Handoff: GEM-X 3D body in Kinetica

For whoever continues this (Codex or Claude). Read `CLAUDE_HANDOFF.md` and
the mandate first. Every rule still applies:

- no fake progress;
- only weights we could ship commercially;
- never commit video or weights;
- stop and ask before anything that costs money or needs a login;
- plain English for the owner.

Milestone 4 is still awaiting the owner's approval. Do not start Milestone
3, 5, 6 or Phase 3.

## What the owner asked for

The owner wants the animation of shirt **number 42** to match the video as
closely as possible, with every joint located and no foot sliding. Unreal
Engine handles playback later (Milestone 5). The owner said "Try gem-x" and
then "Integrate gem-x with what I have in Kinetica Engine".

## What is in place

GEM-X (NVIDIA) estimates a full 3D body (77 SOMA joints, toes included) from
a single camera. It now runs as one stage of Kinetica's preview path:

| Step | Code | What it does |
| --- | --- | --- |
| 1 | `kinetica_preview` (C++) | Finds every person and fits the camera to the pitch markings. Each frame record now includes every person box (`people_px`), the decoder timestamp (`pts_ms`), a 32×18 thumbnail (`fingerprint`) and the camera rotation (`camera.world_to_camera`). |
| 2 | `tools/kinetica_gemx.py` (Python) | Follows one player from a seed. Gives GEM-X our YOLOX-s boxes, our focal length, our camera rotations (`camera_motion` mode "provided") and the native 25 fps timing. Proves it decoded the preview's frames (timestamps must be identical; thumbnails must fit best at zero shift). Writes `motion.json` (`kinetica.body_motion/1`). |
| 3 | `BodyMotion` + `BodyMotionLifter` (C++, `kinetica/src/pitch/`) | Reads and validates `motion.json`, then puts the body on the pitch. Only calibrated frames are placed. One body size is fitted for the clip from the planted feet (refused outside 1.45–2.15 m). The distance is corrected on each planted-foot frame and interpolated in between. |
| 4 | `kinetica_preview --motion motion.json` | Draws the placed body in all four views. Checks that the cameras match the motion file exactly. Prints the placement shift and the planted-foot slide. |

Tests:

- `test_body_motion.cpp` has 15 tests. The full suite passes 393.
- `tools/test_kinetica_gemx.py` has 12 tests and needs numpy only.
- `tools/check_foot_slide.py` compares planted feet with the grass's optical
  flow.

Models:

- `python3 tools/download_models.py --profile gemx` fetches 11 files with
  SHA-256 pins.
- [MODELS.md](MODELS.md) has the source, licence and training data for each.
- GEM-X's own detector (HumanArt, non-commercial) is not used.

`tools/gemx_trial/` is the earlier crop-and-static-camera trial. It is
superseded and kept only to reproduce the first review video.

## How to reproduce

See the README section "3D body with GEM-X". The registered match and its
extracts stay private (see `FOOTAGE.md`). Commands used for the run below,
with outputs outside the repository:

```sh
./build/bin/kinetica_preview match.mp4 $OUT/A --start 91513 --frames 134
.venv-gemx/bin/python tools/kinetica_gemx.py match.mp4 $OUT/A/frames.jsonl $OUT/B/motion.json --seed 91563:4
./build/bin/kinetica_preview match.mp4 $OUT/C --motion $OUT/B/motion.json
.venv-gemx/bin/python tools/check_foot_slide.py match.mp4 $OUT/A/frames.jsonl $OUT/B/motion.json
```

## Result on number 42 (frames 91513–91619)

The run was on Linux x86-64, CPU only, Python 3.13 and torch 2.10.

- Step 1 took about 2 min for 134 frames with the older single-threaded
  preview. GEM-X takes 5 min 4 s for 107 frames on its own; the first
  run's 10 min 34 s shared the CPU with C++ builds. STATUS.md, "Speed",
  has the current timings.
- The followed range ends at the last calibrated frame (91619).
- 57 of 107 frames are calibrated. The other 50 get an interpolated camera
  as input only, and they are not placed.
- GEM-X's 2D fit: median 2.5 px, p95 5.5 px in 1080p.
- Body: 1.86 m. Each of the 22 planted-foot frames alone gives 1.81–1.90 m.
  GEM-X's own body was 1.71 m tall at a matching smaller distance (×1.09).
- Placement moves the joints by a median 0.7 px and a worst 2.1 px from
  GEM-X's own picture.
- Planted feet vs GroundLifter ankles:
  - Across the pitch they agree within 0.1 m on 14 of 17 frames.
  - Along the line of sight they differ by a median 0.5 m.
  - About 0.3 m of that is GroundLifter putting the ankle on the grass.
- The video looks right in every view, but two defects are measured.

## Measured defects and their causes

1. **Foot sliding: median 2.3 m/s, p95 3.8 m/s.**
   - `check_foot_slide.py`: GEM-X's planted foot moves with the grass to a
     median 1.4 px (worst 2.4 px).
   - The calibrated camera disagrees with the grass by a median 2.1 px
     (worst 4.4 px).
   - The per-frame fit also moves the camera between 40.9 and 51.5 m behind
     the halfway line within this one shot. The focal length moves with it:
     focal and distance each change by about 25%, but focal ÷ distance to the
     player stays between 66 and 74. That is the classic distance–zoom
     ambiguity of a narrow view.
   - A broadcast camera does not move during a shot.
2. **Distance wobble without a planted foot.**
   - GEM-X's hip distance jumps by up to about 1.2 m between frames at 45–50 m
     while the camera barely changes (e.g. 91523→91524).
   - The lifter interpolates its correction between planted-foot frames, so
     that wobble passes through: hip speed median 7.5 m/s, worst 29.5 m/s.
   - Real speed over each stretch is 2.5–3.6 m/s.

## Next steps (each needs the owner's OK)

1. **Steady camera.**
   - Fit one camera position per shot, then fit pan, tilt, roll and zoom per
     frame with that position fixed.
   - Refine frame to frame from the background's image motion, anchored to
     the pitch markings.
   - This should also fill most of the 50 uncalibrated frames.
   - Re-run `check_foot_slide.py`. The camera column should fall to the foot
     column.
2. **Steady distance.**
   - On frames without a planted foot, choose the hips' distance along their
     pixel's ray from a smooth path through the planted-foot frames, instead
     of GEM-X's per-frame guess.
   - Report how far each joint moves in pixels, as now.
3. Then lock planted feet in place, map to the UE5 Mannequin and export.
   That is Milestone 5, which needs the go-ahead.
4. **Licence (owner decision).**
   - The GEM-X code's ATTRIBUTIONS.md carries Meta's SAM licence for
     SAM 3D Body without saying what it covers.
   - The weights card says the NVIDIA Open Model License and commercial use.
     See MODELS.md. This is not legal advice.
5. Run the Python stage on Apple Silicon and Windows. Look at GEM-X's ONNX
   folder on Hugging Face for speed (not investigated).

## Other open items from earlier

- Ultralytics code still sits in `kinetica/training/scripts/setup_models.py`
  and `ml/dataset_builder/pose_detector.py`. The mandate says delete it.
- GroundLifter preview: position jitter of 10–50 cm per frame; heights read
  short (median 1.49 m); calibration fails on fast pans.
- Remind the owner to revoke Google Drive link sharing for the match file.
