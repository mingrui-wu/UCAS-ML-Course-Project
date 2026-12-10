#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

usage() {
    echo "Usage: bash scripts/setup_course_env.sh [--active-env | VENV_DIR]"
    echo "  --active-env  Install into the activated Conda or virtual environment."
    echo "  VENV_DIR      Create or reuse a venv (default: data/envs/course-sam31)."
}

if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    --active-env)
        if [[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" ]]; then
            echo "Activate a dedicated Conda environment or venv first." >&2
            exit 2
        fi
        if [[ -z "${VIRTUAL_ENV:-}" && "${CONDA_DEFAULT_ENV:-}" == "base" ]]; then
            echo "Create and activate a dedicated Conda environment, not base." >&2
            exit 2
        fi
        python_bin=$(command -v python)
        active_prefix="${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
        "$python_bin" -c 'import pathlib, sys; sys.exit(0 if pathlib.Path(sys.prefix).resolve() == pathlib.Path(sys.argv[1]).resolve() else "Active environment does not match the Python interpreter")' "$active_prefix"
        ;;
    -*)
        usage >&2
        exit 2
        ;;
    *)
        env_dir="${1:-$root/data/envs/course-sam31}"
        creator="${COURSE_PYTHON:-python3.12}"
        if [[ ! -x "$env_dir/bin/python" ]]; then
            "$creator" -m venv "$env_dir"
        fi
        python_bin="$env_dir/bin/python"
        ;;
esac

echo "Installing course dependencies with $python_bin"
"$python_bin" --version
"$python_bin" -m pip --disable-pip-version-check install \
    --index-url https://download.pytorch.org/whl/cu126 \
    'torch==2.7.1' 'torchvision==0.22.1' 'xformers==0.0.31'
"$python_bin" -m pip --disable-pip-version-check install \
    'torch==2.7.1' 'torchvision==0.22.1' 'numpy==1.26.4' 'setuptools<81' \
    'av==16.0.1' 'pytest==8.4.2' 'einops==0.8.1' \
    'pycocotools==2.0.10' 'psutil==7.0.0' 'huggingface_hub==0.34.3' \
    'opencv-python==4.11.0.86' 'gradio==5.50.0' 'decorator==4.4.2' \
    -e '.[dev,depth,pose,perception,sam31]'
"$python_bin" -m pip check
SDL_AUDIODRIVER=dummy SDL_VIDEODRIVER=dummy "$python_bin" - <<'PY'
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
