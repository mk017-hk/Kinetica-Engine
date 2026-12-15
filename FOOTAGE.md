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
| Used for | Full-match survey, Milestone 4 calibration and GroundLifter preview |

Milestone 4 used 150 uniformly spaced frames and two contiguous ranges,
96,004–96,103 and 3,902–3,931 (inclusive, zero-based). Original file MD5
`bc72017fa89675c7b044c147456ff580` identifies the source copy. Keep review
frames and clips private.

> This is broadcast footage, not a fixed-camera recording. Anyone picking this
> up should confirm the scope of the permission with the project owner before
> relying on it for a shipped dataset — broadcast sport is licensed by the
> competition and its broadcasters, and the terms are specific to this project.

**Note the frame rate.** This match is 25 fps, while the CC0 clip is 30 fps.
Clip timings, velocity calculations and any FPS target must use the source
rate, not an assumed 30.

### Arsenal midfielders • owner-supplied training footage

The project owner reports written permission from Arsenal FC to train
their models on the covered midfielders' footage. The owner supplied
three MP4s. Keep the permission document, source links and any extracts
private. These entries record the stated training scope only. Terms for
redistributing footage or datasets, shipping extracted animations or
commercially distributing trained weights have not been established here.

| Private source ID | Bytes | Drive SHA-256 |
|---|---:|---|
| AFC-MF-01 | 124,193,073 | `918b8541d1d402ac1000120998305e8e5728397bd69ac098c84ab517118b2de6` |
| AFC-MF-02 | 275,641,439 | `765a7f0bb9e873c2f6c639ba756c3dccfd14b239df11542f1ad6025b9e5749ae` |
| AFC-MF-03 | 191,289,992 | `80e47827f1294f74f33845252b2ce7bf8247bdb3087898896a5e49054de6675c` |

All three originals matched the listed SHA-256 values. They are edited
H.264 videos at 1920 × 1080 and 25 fps. Source IDs follow the order in
which the owner supplied the files.

| Source | Video duration | Decoded frames | Candidate to review (inclusive, zero-based) |
|---|---:|---:|---|
| AFC-MF-01 | 05:42.16 | 8,554 | 4637–4687, carrying the ball towards a defender |
| AFC-MF-02 | 08:15.76 | 12,394 | 6731–6781, controlling the ball facing a defender |
| AFC-MF-03 | 07:38.04 | 11,451 | 2073–2119, receiving and turning after a cut |

The sequential video checks decoded all 32,399 frames (21 min 35.96 s)
without warnings, dropped frames or duplicates reported by FFmpeg.
Presentation timestamps advance every 40 ms across each video. A prior
OpenCV seek into AFC-MF-03 produced H.264 reference warnings. All nine
shortlisted intervals match the presentation timestamps. The checks
cannot determine if the original action was slowed during editing.

Sampled frames show introductions, sideline material, foreground
obstructions and end graphics. Two visually confirmed edits start
new shots at frame 5622 in AFC-MF-02 and 2073 in AFC-MF-03. Never
span either boundary with a single motion example. Check for retimed
playback and alternate angles of the same event before using elapsed
time for physics or splitting by match. Restrict the training subjects
to covered midfielders. These samples have no ground-truth 3D labels.

### Private 2D joint gap experiment

The owner requested training after C2. Used the featured red midfielders
in the supplied clips under the owner's reported permission. The signed
agreement was not inspected. These are manually selected, inclusive frame
ranges. Other people, facial features and ball positions are excluded as
training targets. Selections are split by video, without inferring match
identity, playback speed or physical timing.

| Source | Split | Frames |
|---|---|---|
| AFC-MF-01 | Train | 1558–1592, 3863–3913, 4654–4687 |
| AFC-MF-02 | Train | 5645–5659, 6731–6764 |
| AFC-MF-03 | Evaluation only | 2073–2119 |

Private review sheets and observations are kept outside version control.
The labels are detector estimates. No motion capture was supplied.

## Which footage to use for what

The two original calibration clips are complementary, and the broadcast is the *harder*
of the two for the geometry work:

| | CC0 school match | Premier League broadcast |
|---|---|---|
| Camera | Fixed, wide | Cuts, pans, zooms, replays |
| Players in frame | 12–16 | Often 3–6 on tight shots |
| Tracking | Continuous | Cuts break tracks by design |
| Pitch calibration | One homography | Must be re-estimated per frame |

The school field has overlapping American football lines. The Milestone 4
camera comparison uses the cleaner broadcast markings. The shot detector
can miss similar views or fades. Replays with visible paint can pass the
geometry checks, so review the source before interpreting a play.

## Working with a full match

Survey and select short intervals before inference. The historical
Milestone 2 timings used different weights.

```bash
# 1. Survey the whole match cheaply (one sample every 5 s @25fps).
#    ~1080 samples for 90 minutes, a few minutes of wall time.
./build/bin/kinetica_overlay match.mp4 --no-video --stride 125 \
    --csv survey.csv \
    --detector models/yolox_s_coco.onnx \
    --pose     models/movenet_thunder.onnx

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
