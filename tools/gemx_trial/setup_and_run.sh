#!/usr/bin/env bash
# GEM-X trial on the shirt-number-42 dribble from the authorised match.
# Experiment only: nothing here is part of the Kinetica pipeline yet.
#
# Usage: tools/gemx_trial/setup_and_run.sh MATCH.mp4 WORK_DIR [cpu|cuda]
# Needs: python3.10+, ffmpeg, ~8 GB free disk, the project's YOLOX-s model
# (python3 tools/download_models.py). WORK_DIR must be outside the repo.
set -euo pipefail
MATCH=$(realpath "$1"); WORK=$(realpath -m "$2"); DEVICE=${3:-cpu}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
YOLOX="$REPO/models/yolox_s_coco.onnx"
GEMX_COMMIT=4aef1452e5df171deff4f293c08e643eb450981e     # NVlabs/GEM-X
GEMX_HF_REV=b111f2dcf3ebcf57965fd53499cb645dfa5ba25c     # nvidia/GEM-X weights
SOMA_HF_REV=d281db2d01553f7230c56e764cec00fe27ef23f7     # nvidia/SOMA-X tag v0.3.3
[ -f "$YOLOX" ] || { echo "missing $YOLOX: run tools/download_models.py" >&2; exit 1; }
mkdir -p "$WORK/run"; cd "$WORK"

if [ ! -d src ]; then
  git clone https://github.com/NVlabs/GEM-X.git src
  git -C src checkout -q "$GEMX_COMMIT"
fi
if [ ! -x venv/bin/gem-infer ]; then
  python3 -m venv venv
  venv/bin/pip install -q --upgrade pip
  if [ "$DEVICE" = cpu ]; then
    venv/bin/pip install -q "torch==2.10.*" torchvision --index-url https://download.pytorch.org/whl/cpu
  else
    venv/bin/pip install -q "torch==2.10.*" torchvision
  fi
  (cd src && ../venv/bin/pip install -q -e '.[video]' huggingface_hub)
fi
venv/bin/hf download nvidia/GEM-X --revision "$GEMX_HF_REV" --local-dir src/weights \
  body_s240000.ckpt body_config.json vitpose.pth motion_native77_e774_s292175.ckpt \
  motion_stats_raw.npz motion_native77.yaml body_video_native77.yaml LICENSE
venv/bin/hf download nvidia/SOMA-X --revision "$SOMA_HF_REV" --local-dir src/assets/soma \
  SOMA_neutral.npz SOMA_template_rig.usda SOMA_procedural_transforms.json correctives_model.pt LICENSE README.md

# GEM-X's documented detector (YOLOX-X HumanArt) was trained on Human-Art,
# which is non-commercial. Use the project's Apache-2.0 YOLOX-s COCO instead;
# GEM-X decodes its raw (1, N, 85) output natively.
W="$WORK/src/weights"
sed -e "s#../../weights/yolox_humanart.onnx#$YOLOX#" -e "s#../../weights/#$W/#" \
  src/docs/configs/body_video_native77.yaml > run/no42.yaml

# Number 42 receives the ball, dribbles and passes: frames 91513-91646 (25 fps).
# Seed = his box centre at frame 91563, measured from the Milestone 4 preview.
venv/bin/pip install -q onnxruntime opencv-python-headless
venv/bin/python -I "$REPO/tools/gemx_trial/follow_crop.py" "$MATCH" "$YOLOX" \
  91513 91646 91563 474 541 360 720 run/no42.mp4 run/no42_crop.json

(cd src && ../venv/bin/gem-infer motion-video --task body --input ../run/no42.mp4 \
  --config ../run/no42.yaml --camera-mode static --device "$DEVICE" --postprocess --soma-assets assets/soma \
  --output ../run/no42_motion.pt)

# GEM-X normalises to 30 fps; rebuild that timeline for the review overlay.
ffmpeg -loglevel error -y -i run/no42.mp4 -vf fps=30 run/no42_30.mp4
(cd src && ../venv/bin/python "$REPO/tools/gemx_trial/compare.py" ../run/no42_motion.pt \
  assets/soma ../run/no42_30.mp4 ../run/review)
echo "Review video: $WORK/run/review/review.mp4"
