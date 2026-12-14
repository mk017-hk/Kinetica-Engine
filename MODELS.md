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

No weights are bundled with this repository. `tools/download_models.py` fetches
them into `models/`, which is gitignored. The pipeline stops with a clear error
when a required model is absent — it never substitutes synthetic output.

### Detection — cleared for commercial use

Megvii's YOLOX, Apache-2.0, trained on COCO 2017. We use the `person` class and
map it to our internal `player` class. COCO annotations are CC-BY-4.0; the
images carry their own Flickr terms, which is the normal arrangement for
detection weights.

| Model | File | Input | Licence | Training data | SHA-256 |
|-------|------|-------|---------|---------------|---------|
| YOLOX-tiny | `yolox_tiny_coco.onnx` | 416×416 | Apache-2.0 | COCO 2017 | `427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7` |
| YOLOX-s | `yolox_s_coco.onnx` | 640×640 | Apache-2.0 | COCO 2017 | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` |
| YOLOX-m | `yolox_m_coco.onnx` | 640×640 | Apache-2.0 | COCO 2017 | `21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f` |

Source: [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX),
mirrored as ONNX at [hr16/yolox-onnx](https://huggingface.co/hr16/yolox-onnx).

### 2D pose — MoveNet SinglePose Thunder

| File | Input | Licence | Training data | SHA-256 |
|------|-------|---------|---------------|---------|
| `movenet_thunder.onnx` | RGB 256×256 | Apache-2.0 | COCO and Google Active | `3dca9f6e5f8a64dc9935a5be06fd8bf81bf01e696c9c05c6f2a650e0a401b763` |

Google [documents the training sources](https://blog.tensorflow.org/2021/05/next-generation-pose-detection-with-movenet-and-tensorflowjs.html).
Active is Google's internal set of labelled yoga, fitness and dance video frames.
The [ONNX conversion and licence](https://huggingface.co/Xenova/movenet-singlepose-thunder/tree/38296077a99667cdad67af5096ce7eeb9b327453)
cover the distributed model. As with COCO, this does not grant rights to redistribute
the training media. Active cannot be independently audited here. Keep the
Apache-2.0 licence and applicable notices with any redistribution of the weights.

### Historical Milestone 2 models — excluded from all download profiles

| Model | File | Input | Licence | Training data | SHA-256 |
|-------|------|-------|---------|---------------|---------|
| RTMPose-t | `rtmpose_t_body7_256x192.onnx` | 256×192 | Apache-2.0 (weights) | body7 | `a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f` |
| RTMPose-s | `rtmpose_s_body7_256x192.onnx` | 256×192 | Apache-2.0 (weights) | body7 | `9aeb635b83f86aea45cf45d85798f7eba1a162de8e0d721c44e54fe5eebaf47d` |
| RTMPose-m | `rtmpose_m_body7_256x192.onnx` | 256×192 | Apache-2.0 (weights) | body7 | `5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c` |

Source: [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose), mirrored at
[Tau-J/RTMPose](https://huggingface.co/Tau-J/RTMPose).

> **Open licensing question.** The weights are Apache-2.0, but `body7` is a
> combined training set: COCO, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe
> and PoseTrack18. Several of those carry research-only or non-commercial terms.
> Under rule 3 above, the checkpoint inherits the most restrictive of them.
>
These historical results do not apply to MoveNet. Do not use body7.

### Rejected

| Model | Why rejected |
|-------|--------------|
| Ultralytics YOLOv8/v11 | AGPL-3.0 — incompatible with shipping a commercial game |
| YOLOX trained on HumanArt | Weights are Apache-2.0 but **HumanArt is CC BY-NC-ND 4.0**, i.e. non-commercial. Training data fails rule 3 |

## Obtaining models

```bash
python3 tools/download_models.py              # balanced set (yolox-s + MoveNet)
python3 tools/download_models.py --profile fast      # yolox-tiny + MoveNet
python3 tools/download_models.py --profile accurate  # yolox-m  + MoveNet
python3 tools/download_models.py --list       # provenance for every model
python3 tools/download_models.py --verify     # checksums of what is installed
```

No account, API key or payment is needed. Weights land in `models/`, which is
gitignored.

> The older `kinetica/training/scripts/setup_models.py` downloads
> **Ultralytics YOLOv8** and **violates the licensing policy above**. Do not
> use it; it is superseded by `tools/download_models.py` and should be deleted.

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
