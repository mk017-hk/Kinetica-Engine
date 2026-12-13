# Kinetica Module Status

Last updated: 2026-12-13 (Milestone 2: detection + 2D pose on real video)

## Milestone 2 — done

Player detection and 2D pose now run on real football footage through ONNX
Runtime, with an annotated overlay and measured throughput.

**Test clip**: 40 s of Belmont HS vs Cambridge boys varsity soccer, 1920×1080
@ 30 fps, **CC0 1.0 (public domain)**, from the Internet Archive. Not committed
(see `.gitignore`); `tools/download_models.py` fetches models, the clip is
documented in README.

**Measured on this x86_64 Linux container, 4 cores, CPU only** — an Apple
Silicon Mac mini should be considerably faster, and CoreML is not used here:

| Profile | Detector | Pose | Detections/frame | Detect ms | Pose ms | **FPS** |
|---------|----------|------|-----------------|-----------|---------|---------|
| fast | YOLOX-tiny 416 | RTMPose-t | 12.6 | 40.6 | 114.3 | **5.66** |
| default | YOLOX-s 640 | RTMPose-s | 16.5 | 118.9 | 194.8 | **2.97** |
| accurate | YOLOX-m 640 | RTMPose-m | 14.8 | 229.4 | 307.3 | **1.79** |

Reproduce:
```bash
python3 tools/download_models.py
./build/bin/kinetica_overlay clip.mp4 overlay.mp4 \
    --detector models/yolox_s_coco.onnx \
    --pose     models/rtmpose_s_body7_256x192.onnx
```

**What was built**
- `PlayerDetector` now decodes three output layouts (YOLOv8, YOLOX grid/stride,
  MMDeploy dets+labels) with configurable preprocessing (letterbox, scale,
  channel order), and adopts the model's own input resolution.
- `SinglePoseEstimator` now decodes SimCC (RTMPose) as well as heatmaps (HRNet).
- Both prefer **ONNX Runtime** over OpenCV DNN. This was necessary, not
  cosmetic: OpenCV 4.6 cannot parse RTMPose's 3-input `Clip` node.
- New `kinetica_overlay` tool: detection → pose → tracking → annotated video.

**Cross-check**: the OpenCV-DNN and ONNX Runtime paths produced byte-identical
detection counts (885 over 60 frames) before OpenCV was dropped for pose.

**Known issues carried into Milestone 3**
- The detector finds *every* person, including spectators and players on the
  adjacent pitch. Needs pitch-region filtering (Milestone 4 gives the geometry).
- `PlayerIDManager` saturates its 22-ID cap and logs "Max players reached"
  repeatedly — ID churn, which is exactly what Milestone 3 must fix.
- Occluded legs behind the broadcast score bug produce stretched leg segments.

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
| `hm_tests` | **229 / 229 pass** |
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
| M1: Player detection | ONNX Runtime | **Hard error** — correct, no fake output |
| M1: 2D pose estimation | ONNX Runtime | **Hard error** — correct, no fake output |
| M1: 2D→3D depth lifting | LibTorch | Silently uses a **geometric fallback** |
| M4: TCN neural classifier | ONNX Runtime | Returns Unknown; heuristic used instead |
| Motion embedding | ONNX Runtime | Silently returns a **hand-rolled embedding** |

As of Milestone 2 detection and 2D pose **do run**, through ONNX Runtime, on
real footage. The classifier/embedding/style/diffusion modules still need
trained weights that do not exist yet.

### Untested

- **M1: Pose estimation** — now covered by 7 Milestone 2 tests (contract +
  one gated real-model test); the SimCC and YOLOX decoders are verified by the
  real run rather than by unit tests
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
| Rename HyperMotion → Kinetica | **Not started** — 154 tracked files, 540 occurrences |
| Remove Ultralytics YOLO (AGPL-3.0) | **Dropped from requirements**; `setup_models.py` still uses it and should be deleted |
| `MODELS.md` provenance registry | **Done** — real entries with licences and SHA-256 |
| gitignore video + weights | **Done** |
| Permissive model download script | **Done** — `tools/download_models.py` (YOLOX + RTMPose) |
| Pose checkpoint cleared for shipping | **Open** — RTMPose body7 training mix is research-only; see MODELS.md |
| Apple Silicon / CoreML verification | **Not possible here** — this is x86_64 Linux |
| Windows verification | **Not possible here**; CI is Linux-only |

## Streaming Pipeline Limitations

The streaming pipeline (`--streaming`) runs decode, inference and analysis
concurrently but produces per-player clips without the full dataset pipeline.
It does NOT run clip extraction, quality filtering, motion classification,
clustering, or structured database export.

Use standard (non-streaming) mode via `kinetica_analyse_match` for the complete
pipeline.
