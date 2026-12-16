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
map it to our internal `player` class. `tools/kinetica_ball.py` uses the same
YOLOX-s weights' `sports ball` class (COCO 32) to find the ball; no other
model or data is involved (training cones are found by shape and colour). COCO annotations are CC-BY-4.0; the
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

### 3D body — NVIDIA GEM-X Body Motion (one licence question open)

Hand replay reuses the saved native77 ViTPose picture points and SOMA
rotations listed here. The fitting code is a CPU optimiser. It runs no
additional network and downloads no weights. The licence and training-data
caveats below still apply.

Turns a followed player's video into a 3D body (77 joints, with foot
contacts) in the camera's coordinates. `tools/kinetica_gemx.py` runs it with
Kinetica's own boxes, calibrated camera and 25 fps timing; `BodyMotionLifter`
puts the result on the pitch. Fetch with `python3 tools/download_models.py
--profile gemx` (7.3 GB, into `models/gemx/`).

| Part | File (under `models/gemx/`) | Licence | Training data | SHA-256 |
|------|------|---------|---------------|---------|
| Body features (DINOv3 ViT-H backbone) | `body_s240000.ckpt` | NVIDIA Open Model License | See below | `e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959` |
| 77-joint 2D keypoints (ViTPose, DINOv3-H) | `vitpose.pth` | NVIDIA Open Model License | See below; not documented separately | `8e3eec71dbd6bb745eba8c6debe3e4b97bcfd1d01f300099f2eedf50b9a80c8e` |
| Body motion over time | `motion_native77_e774_s292175.ckpt` | NVIDIA Open Model License | See below | `c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa` |
| Motion normalisation statistics | `motion_stats_raw.npz` | NVIDIA Open Model License | — | `b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6` |
| Release settings | `body_video_native77.yaml` | NVIDIA Open Model License | — | `796a306aca61e0c928888a23d74996740795bfa7cd1735bdc184d1e5274a02d7` |
| SOMA 0.3.3 body model | `soma/SOMA_neutral.npz` | Apache-2.0 | SizeUSA, TripleGangers and Bones RigPlay scans, bought by NVIDIA | `5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63` |
| SOMA rig | `soma/SOMA_template_rig.usda` | Apache-2.0 | as above | `a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856` |
| SOMA procedural transforms | `soma/SOMA_procedural_transforms.json` | Apache-2.0 | as above | `9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509` |
| SOMA correctives | `soma/correctives_model.pt` | Apache-2.0 | as above | `411d061a651051a7a4ec941543495d35eac21e5a7a69c8ce042b89cd12772a43` |

Sources, pinned: weights from
[nvidia/GEM-X](https://huggingface.co/nvidia/GEM-X/tree/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c)
at revision `b111f2dcf3ebcf57965fd53499cb645dfa5ba25c`; SOMA from
[nvidia/SOMA-X](https://huggingface.co/nvidia/SOMA-X/tree/d281db2d01553f7230c56e764cec00fe27ef23f7)
at `d281db2d01553f7230c56e764cec00fe27ef23f7` (tag v0.3.3); code from
[NVlabs/GEM-X](https://github.com/NVlabs/GEM-X) at commit
`4aef1452e5df171deff4f293c08e643eb450981e`, Apache-2.0 (a few hand and camera
utilities are OpenMDW-1.1, which is also permissive). Every SHA-256 above
matches the hash Hugging Face publishes for that revision. None of these is
gated; no account is needed.

**Training data**, from the model card at that revision: about 1 million
images and 300 hours of video, combining "synthetic human-motion video
rendered from NVIDIA in-house motion-capture data with real-world visual data
released under licenses compatible with commercial use", labelled
automatically by models "released under licenses compatible with commercial
use". The card states: "This model is ready for commercial or non-commercial
use."

**Licence.** The card puts the weights under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
(last modified 24 October 2025). In its words, "Models are commercially
usable", derivative models may be made and shared, and "NVIDIA does not claim
ownership to any outputs generated using the Models". Anyone who redistributes
the weights must include the agreement and the notice "Licensed by NVIDIA
Corporation under the NVIDIA Open Model License". The rights end for anyone
who bypasses the model's safety guardrails, or who sues claiming the model
infringes their copyright or patents. The weights repository also contains an
Apache-2.0 `LICENSE` file; we follow the card, which is the stricter of the
two. Kinetica uses the weights to make animation and does not ship them.

> **Open licensing question — owner to decide before shipping.** GEM-X's body
> network uses a DINOv3 ViT-H/16+ backbone, its loader accepts SAM 3D Body
> checkpoints, and its `ATTRIBUTIONS.md` reproduces Meta's **SAM License**
> (19 November 2025) for SAM 3D Body without saying which files or weights it
> covers. If the released weights descend from SAM 3D Body or DINOv3 weights,
> Meta's terms apply as well. The SAM License allows commercial use and
> derivative works, but is not a plain permissive licence: redistributed copies
> must carry it, use must follow trade-control law (no military, weapons or
> espionage uses), and reverse engineering is not allowed. None of this limits
> the animation clips themselves as far as the text shows, but it is a legal
> judgement, so it is recorded here rather than assumed. This is **not legal
> advice**.

GEM-X's own person detector, `yolox_humanart.onnx`, is **not** used or
downloaded (see Rejected). Kinetica gives GEM-X its YOLOX-s COCO boxes instead.

Python packages: `tools/gemx_requirements.txt` (PyTorch 2.10 and the GEM-X
package at the pinned commit, which brings SOMA 0.3.3).

**ONNX copies (made locally, never downloaded or committed).**
`tools/export_gemx_onnx.py` converts the two DINOv3 image backbones inside
the GEM-X checkpoints (the native77 ViTPose detector's and the body
network's) to ONNX, and also makes 8-bit copies of them. They are the same
weights in another file format, so the GEM-X licence notes above, including
the open question, apply to them unchanged. No new training data is
involved. `models/gemx/onnx/manifest.json` records the SHA-256 of each
source checkpoint, so the stage refuses ONNX files made from other weights.
Tools used: onnx and onnxscript (Apache-2.0) and onnxruntime (MIT).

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
| YOLOX trained on HumanArt | Weights are Apache-2.0 but **HumanArt is CC BY-NC-ND 4.0**, i.e. non-commercial. Training data fails rule 3. This is GEM-X's default detector (`yolox_humanart.onnx`); Kinetica replaces it |

## Obtaining models

```bash
python3 tools/download_models.py              # balanced set (yolox-s + MoveNet)
python3 tools/download_models.py --profile fast      # yolox-tiny + MoveNet
python3 tools/download_models.py --profile accurate  # yolox-m  + MoveNet
python3 tools/download_models.py --profile gemx      # GEM-X 3D body + SOMA (7.3 GB)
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

### Kinetica joint gap experiment v1 • private research only

- Source is `tools/train_joint_gaps.py`, a three-coefficient linear
  regression trained from scratch with PyTorch. There are no pretrained
  initial weights. The teacher is the registered MoveNet Thunder above.
- Training examples are 2D limb tracks from AFC-MF-01 and AFC-MF-02.
  AFC-MF-03 is held out by file hash. See FOOTAGE.md for the permitted
  subjects and frame ranges. No original match or GEM-X data was used
  for fitting this model.
- The owner reports written permission for training. Rights to distribute
  these weights or derived data remain unverified. Keep all such files
  private and out of the product. The experiment is independent of C2.
- SHA-256 of the private CPU checkpoint is
  `1ef0cc1d304195047db76e27150f1dd35ff0effb27d82d645470f292fd8d742d`.
