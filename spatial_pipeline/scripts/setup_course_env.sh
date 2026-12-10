#!/usr/bin/env bash
set -eo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
env_dir=$1
if [[ -z "$env_dir" ]]; then
    env_dir="$root/data/envs/course-sam31"
fi
python_bin=$COURSE_PYTHON
if [[ -z "$python_bin" ]]; then
    python_bin=python3.12
fi

if [[ ! -x "$env_dir/bin/python" ]]; then
    "$python_bin" -m venv "$env_dir"
fi
"$env_dir/bin/python" -m pip --disable-pip-version-check install \
    --index-url https://download.pytorch.org/whl/cu126 \
    'torch==2.7.1' 'torchvision==0.22.1' 'xformers==0.0.31'
"$env_dir/bin/python" -m pip --disable-pip-version-check install \
    'torch==2.7.1' 'torchvision==0.22.1' 'numpy==1.26.4' 'setuptools<81' \
    'av==16.0.1' 'pytest==8.4.2' 'einops==0.8.1' \
    'pycocotools==2.0.10' 'psutil==7.0.0' 'huggingface_hub==0.34.3' \
    'opencv-python==4.11.0.86' 'gradio==5.50.0' 'decorator==4.4.2' \
    -e '.[dev,depth,pose,perception,sam31]'
"$env_dir/bin/python" -m pip check
SDL_AUDIODRIVER=dummy SDL_VIDEODRIVER=dummy "$env_dir/bin/python" - <<'PY'
import torch
import torchvision
from depth_anything_3.api import DepthAnything3
from moge.model.v2 import MoGeModel
from sam3.model_builder import build_sam3_multiplex_video_predictor
from transformers import Qwen2_5_VLForConditionalGeneration

print("torch:", torch.__version__, "torchvision:", torchvision.__version__, "CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("Torch cannot initialize CUDA. Check the NVIDIA driver and CUDA device visibility.")
print(torch.cuda.get_device_name(), "and all four model entry points imported")
PY
