# Model Registry

Every model this project uses must be listed here with its **source**, **licence**
and **training data** before it is wired into the pipeline.

## Licensing policy

Kinetica is intended to ship inside a commercial game. That rules out a lot of
otherwise-popular computer vision code.

**Rules:**

1. **No AGPL-3.0.** This excludes Ultralytics YOLO (v5/v8/v11) — both the code
   and the weights, since the weights are distributed under the same licence.
2. **Permissive only** for anything in the shipping path: Apache-2.0, MIT,
   BSD-2/3-Clause.
3. **Check the training data, not just the code licence.** A permissively
   licensed repo can publish weights trained on a non-commercial dataset
   (e.g. anything derived from Human3.6M, or a "research use only" sports set).
   The weights inherit that restriction.
4. **Record provenance before use.** No model goes into the main path until it
   has a row in the table below.

### Why not Ultralytics

Ultralytics YOLOv8 is AGPL-3.0. Linking it into a product obliges us to offer
the complete corresponding source of the whole work under the AGPL. That is not
compatible with shipping a commercial game. An Ultralytics commercial licence
can be bought, but that is a paid decision and is not assumed here.

### Preferred permissive alternatives

| Need | Candidate | Licence | Notes |
|------|-----------|---------|-------|
| Person detection | RTMDet (MMDetection) | Apache-2.0 | COCO-trained; `person` class |
| Person detection | YOLOX | Apache-2.0 | COCO-trained; ONNX export supported |
| 2D pose (top-down) | RTMPose (MMPose) | Apache-2.0 | COCO-17 keypoints, ships ONNX |
| 2D pose (top-down) | HRNet (MMPose) | MIT | COCO-17 keypoints |

These still need their **training data** checked per checkpoint — see rule 3.
COCO itself is CC-BY-4.0 for the annotations, with the images under their own
Flickr terms, which is the usual arrangement for detection weights and is
generally accepted for commercial use. That assessment is **not legal advice**;
confirm before shipping.

## Models in use

*None yet.* No weights are bundled with this repository and none are downloaded
automatically. The pipeline stops with a clear error when a required model is
absent — it does not substitute synthetic output.

| Model | Role | Source URL | Licence | Training data | SHA-256 | Added |
|-------|------|-----------|---------|---------------|---------|-------|
| — | — | — | — | — | — | — |

## Obtaining models

Weights are **never committed** to this repository (see `.gitignore`). They are
fetched or exported by a setup script into `models/`, which is ignored.

> The current `hypermotion/training/scripts/setup_models.py` downloads
> **Ultralytics YOLOv8** and therefore **violates the licensing policy above**.
> It must be replaced with an RTMDet/YOLOX + RTMPose fetcher before use.
> See STATUS.md.

## Internal models (trained by us)

Models we train ourselves from the `ml/` package carry no third-party licence,
but the **training data** still does. Record the dataset for each one here.

| Model | Input → Output | Trained on | Status |
|-------|----------------|-----------|--------|
| TemporalConvNet | `features [B,T,70]` → `logits [B,T,16]` | — | Not trained |
| MotionEncoder | `joint_positions [B,T,66]` → `motion_embedding [B,128]` | — | Not trained |
| MotionPredictor | `context_frames [B,T,132]` → `predicted_frames [B,T,132]` | — | Not trained |
| StyleEncoder | `motion_features [B,T,201]` → `style_embedding [B,64]` | — | Not trained (Phase 3) |
| Diffusion denoiser | `noisy_motion, timestep, condition` → `predicted_noise` | — | Not trained (Phase 3) |

All exports target **ONNX opset 17** to match the C++ runtime.
