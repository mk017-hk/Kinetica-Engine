# Kinetica Module Status

Last updated: 2026-12-13 (Milestone 1 audit)

Project is still named **HyperMotion** throughout the source tree. The rename to
**Kinetica** is pending — see "Outstanding mandate items" below.

## Audit evidence (2026-12-13)

Measured on an **x86_64 Linux** container (4 cores, GCC 13.3, CMake 3.28,
OpenCV 4.6.0, Eigen 3.4.0, nlohmann/json 3.11.3). **Not** verified on Apple
Silicon macOS or Windows.

| Check | Result |
|-------|--------|
| CMake configure | Pass (3.7 s, system deps) |
| Build (Release, tools + tests + demo) | Pass, 0 errors |
| `hm_tests` | **222 / 222 pass** (74 ms) |
| `hm_demo -v` | Pass — 195 frames → 5 segments → 3 clips → 3 exported (40 ms) |
| `kinetica_analyse_match <video>` with no models | **Exits 1 with a clear error** (correct) |
| ONNX Runtime (C++) | Not found — neural inference modules are stubs |
| LibTorch | Disabled — 2D→3D lifting falls back to geometry |

## Honest module classification

### Real — implemented, tested, runs today

| Module | Namespace | Tests | Notes |
|--------|-----------|-------|-------|
| Core Types | `hm::` | 33 | 22-joint skeleton, 6D rotation |
| MathUtils | `hm::` | 26 | Euler/quat/6D round-trips, FK |
| Config I/O | `hm::` | 12 | Full round-trip incl. feature flags |
| M2: Skeleton Mapping | `hm::skeleton::` | 12 | COCO-17 → 22-joint |
| M3: Signal Processing | `hm::signal::` | 16 | Outlier, Sav-Gol, Butterworth, quat smoothing |
| M4: Segmentation (heuristic) | `hm::segmenter::` | 15 | Velocity/angular heuristics only |
| M7: Export (BVH + JSON) | `hm::xport::` | 22 | BVH verified to load in Blender |
| Tracking | `hm::tracking::` | 8 | Hungarian + ReID, **never run on real video** |
| Canonical Motion | `hm::motion::` | 9 | Limb stabilisation, local-space |
| Analysis / Fingerprint | `hm::analysis::` | 8 | 18D feature vectors |
| Dataset / Clip extraction | `hm::dataset::` | 11 + integration | Quality filter, DB export |
| Logger | `hm::` | — | Untested but trivial |

### Real code, but blocked on models (cannot run today)

| Module | Backend | Behaviour without a model |
|--------|---------|---------------------------|
| M1: Player detection | `cv::dnn` | **Hard error** — correct, no fake output |
| M1: 2D pose estimation | `cv::dnn` | **Hard error** — correct, no fake output |
| M1: 2D→3D depth lifting | LibTorch | Silently uses a **geometric fallback** |
| M4: TCN neural classifier | ONNX Runtime | Returns Unknown; heuristic used instead |
| Motion embedding | ONNX Runtime | Silently returns a **hand-rolled embedding** |

`cv::dnn` reads ONNX directly, so **detection and 2D pose can run in this build
as soon as permissively licensed weights exist** — ONNX Runtime is not required
for them. Only the classifier/embedding/style/diffusion modules need it.

### Untested

- **M1: Pose estimation** — 8 source files, **zero unit tests**
- **M6: Style fingerprinting** — zero tests (Phase 3, out of scope)
- **M5: ML generation** — only the noise scheduler is tested (13 tests)
- **Streaming pipeline** — zero tests despite being marked "Complete"
- **Studio GUI** — zero tests (Phase 3, out of scope)
- **`ml/` Python package** — 30 files, 6,001 lines, **parse cleanly but have
  never been executed**. torch, cv2, scipy and faiss are not installed here.

### Does not exist yet

| Needed for | Component | Status |
|-----------|-----------|--------|
| Milestone 4 | Pitch-line / camera calibration, homography | **No code at all** |
| Milestone 4 | Metre-scale positions and speeds | **No code at all** |
| Milestone 5 | UE5 Mannequin bone mapping | **No code at all** |
| Milestone 5 | FBX export | **No code at all** (only BVH + JSON) |
| Milestone 6 | Quality report (jitter / foot-slide / coverage) | **No code at all** |

## Known correctness defects

1. **`MotionEmbedder` fabricates embeddings.** With no ONNX model it returns a
   hand-computed feature vector that is *not* a learned embedding, with no
   warning. This violates the "no fake progress" rule and should either log
   loudly or fail. **Not yet fixed** — changing it alters behaviour.
2. **`DepthLifter` geometric fallback is on by default.** 3D output is produced
   from heuristics rather than a model, silently.
3. **Streaming pipeline is not at parity** with the batch pipeline: no clip
   extraction, quality filtering, classification, clustering or database export.

## Outstanding mandate items

| Item | Status |
|------|--------|
| Rename HyperMotion → Kinetica | **Not started** — 304 files reference it |
| Remove Ultralytics YOLO (AGPL-3.0) | **Not done** — in `ml/requirements.txt` and `setup_models.py` |
| `MODELS.md` provenance registry | **Created** (empty table — no models yet) |
| gitignore video + weights | **Done** |
| Permissive model download script | **Not started** (RTMDet/YOLOX + RTMPose) |
| Apple Silicon / CoreML verification | **Not possible here** — this is x86_64 Linux |
| Windows verification | **Not possible here**; CI is Linux-only |

## Streaming Pipeline Limitations

The streaming pipeline (`--streaming`) runs decode, inference and analysis
concurrently but produces per-player clips without the full dataset pipeline.
It does NOT run clip extraction, quality filtering, motion classification,
clustering, or structured database export.

Use standard (non-streaming) mode via `kinetica_analyse_match` for the complete
pipeline.
