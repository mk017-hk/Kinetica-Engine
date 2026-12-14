# Footage Register

Every video used to develop or evaluate Kinetica is recorded here with its
source and the rights under which we hold it.

**Video is never committed to this repository** (see `.gitignore`). This file
records provenance only.

## Rules

1. Test only on footage we have the right to use: our own recordings,
   openly licensed clips, or material covered by written permission.
2. Record the source and the rights for every clip before using it.
3. Distinguish **R&D use** (validating the pipeline) from **derived-data use**
   (shipping animations extracted from the footage). They are not the same
   permission, and the second is the one that matters for a commercial product.
4. **Keep permission documents and personal details out of this repository.**
   Record the scope here; store the signed document privately.

## Registered footage

### Belmont HS vs Cambridge — boys varsity soccer, 2025-09-11

| | |
|---|---|
| Source | Internet Archive, item `snafuinfinitysoccer-boys_091125-vs-cambridge` |
| URL | https://archive.org/details/snafuinfinitysoccer-boys_091125-vs-cambridge |
| Licence | **CC0 1.0 Universal** (public domain dedication) |
| Rights holder | Belmont Media Center (dedicated to the public domain) |
| R&D use | Yes |
| Derived-data use | Yes — CC0 imposes no restrictions |
| Used for | Milestone 2 detection + 2D pose validation |
| Extract | 40 s from ~25:00, 1920×1080 @ 30 fps |

Full match is 88 minutes, available as 854×480 h.264 and 1920×1080 MPEG2-TS.
The 1080p source is ~13 GB, so segments are extracted by byte range rather
than downloaded whole.

### Manchester United vs Manchester City — Premier League broadcast

| | |
|---|---|
| Content | Televised Premier League match, Old Trafford. Broadcast feed with league and broadcaster graphics |
| Source | Supplied by the project owner |
| Licence | Written permission, held privately by the project owner |
| R&D use | Yes |
| Derived-data use | Yes, per the project owner |
| Document | **Not in this repository.** Held privately by the project owner |
| Format | 1920×1080, **25 fps**, h264, 145,462 frames, 97 min, 2.7 GB |
| Used for | Full-match survey; segment extraction for Milestones 3–6 |

> This is broadcast footage, not a fixed-camera recording. Anyone picking this
> up should confirm the scope of the permission with the project owner before
> relying on it for a shipped dataset — broadcast sport is licensed by the
> competition and its broadcasters, and the terms are specific to this project.

**Note the frame rate.** This match is 25 fps, while the CC0 clip is 30 fps.
Clip timings, velocity calculations and any FPS target must use the source
rate, not an assumed 30.

## Which footage to use for what

The two registered clips are complementary, and the broadcast is the *harder*
of the two for the geometry work:

| | CC0 school match | Premier League broadcast |
|---|---|---|
| Camera | Fixed, wide | Cuts, pans, zooms, replays |
| Players in frame | 12–16 | Often 3–6 on tight shots |
| Tracking | Continuous | Cuts break tracks by design |
| Pitch calibration | One homography | Must be re-estimated per frame |

Develop tracking and pitch calibration against the fixed-camera clip, where
the geometry is stable, then prove it on the broadcast. Shot-boundary
detection is a prerequisite for using broadcast footage at all: a track must
not be carried across a camera cut, and replays and crowd shots should be
skipped rather than analysed.

## Working with a full match

A 90-minute match is ~162,000 frames. Measured throughput on a 4-core x86_64
CPU is 1.8–5.7 FPS, so a full pass takes **8–25 hours**. Full-length runs
belong on faster hardware; development uses representative segments.

```bash
# 1. Survey the whole match cheaply (one sample every 5 s @30fps).
#    ~1080 samples for 90 minutes, a few minutes of wall time.
./build/bin/kinetica_overlay match.mp4 --no-video --stride 150 \
    --csv survey.csv \
    --detector models/yolox_tiny_coco.onnx \
    --pose     models/rtmpose_t_body7_256x192.onnx

# 2. Inspect the profile and choose segments.
python3 tools/pick_segments.py survey.csv

# 3. Extract them.
python3 tools/pick_segments.py survey.csv --video match.mp4 --cut \
    --out-dir segments
```

`pick_segments.py` picks across four categories rather than simply the busiest
moments, because each stresses a different part of the pipeline:

| Category | What it is | Why it matters |
|----------|-----------|----------------|
| `crowded` | Most players in frame | Worst case for ID switches |
| `variable` | Largest swings in player count | Camera cuts, pans, substitutions |
| `steady` | Stable, moderately populated play | Best for hand labelling and pitch calibration |
| `sparse` | Few players | Clean tracking baseline |

Cut clips go to `segments/`, which is gitignored.
