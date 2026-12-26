#!/usr/bin/env bash
set -euo pipefail
# Usage: bash train.sh /path/to/my_dataset

if [[ $# -ne 1 || ! -d "$1" ]]; then
    echo "Usage: bash train.sh /path/to/my_dataset (an existing directory)" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
data=$(cd "$1" && pwd)

# Gemini mounts a model directly or one level below a mount point.
mounts=("${GEMINI_PRETRAIN:-}" "${GEMINI_PRETRAIN2:-}" "${GEMINI_PRETRAIN3:-}"
        /gemini/pretrain{,2,3} /gemini/predata{,2,3})
MODEL_DIR=$(python - "${MODEL_DIR:-}" "${mounts[@]}" <<'PY'
import json
import sys
from pathlib import Path

name = "Qwen2.5-VL-3B-Instruct"
if sys.argv[1]:
    configs = [Path(sys.argv[1]) / "config.json"]
else:
    configs = []
    for mount in sys.argv[2:]:
        if mount and Path(mount).is_dir():
            configs.append(Path(mount) / "config.json")
            configs.extend(Path(mount).glob("*/config.json"))

matches = set()
for config in configs:
    try:
        model = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if not isinstance(model, dict) or model.get("model_type") != "qwen2_5_vl":
        continue
    text = model.get("text_config", model)
    if (
        model.get("architectures") == ["Qwen2_5_VLForConditionalGeneration"]
        and isinstance(text, dict)
        and text.get("hidden_size") == 2048
        and text.get("num_hidden_layers") == 36
    ):
        matches.add(config.parent)

preferred = {path for path in matches if path.name == name}
matches = {path.resolve() for path in (preferred or matches)}
if len(matches) != 1:
    reason = "Multiple matching models" if matches else "No matching model"
    sys.exit(f"{reason}. Set MODEL_DIR to the {name} directory.")
print(matches.pop())
PY
)

output_root=${GEMINI_DATA_OUT:-.}
if [[ -z ${GEMINI_DATA_OUT:-} && -d /gemini/output ]]; then
    output_root=/gemini/output
fi
output=${OUTPUT_DIR:-"$output_root/adapter"}

dataset=$(python - "$data" "$output" <<'PY'
import json
import sys
from pathlib import Path

import av
import torch

root, output = map(Path, sys.argv[1:])
if output.exists() and (not output.is_dir() or any(output.iterdir())):
    sys.exit(f"Output already exists. Set OUTPUT_DIR to an empty directory: {output}")

registry = root / "dataset_info.json"
if not registry.is_file():
    sys.exit(f"Missing {registry}. Pass the exported training directory.")
info = json.loads(registry.read_text(encoding="utf-8"))
names = {"spatial_qa", "course_train"}.intersection(info)
if len(names) != 1:
    sys.exit("Register exactly one of spatial_qa or course_train in dataset_info.json.")
name = names.pop()
entry = info[name]
if not isinstance(entry, dict) or entry.get("formatting") != "sharegpt":
    sys.exit(f"{name}: expected ShareGPT formatting in dataset_info.json.")
columns = {"messages": "messages", "videos": "videos"}
tags = {
    "role_tag": "role", "content_tag": "content",
    "user_tag": "user", "assistant_tag": "assistant",
}
for key, expected in (("columns", columns), ("tags", tags)):
    fields = entry.get(key)
    if not isinstance(fields, dict) or any(fields.get(k) != v for k, v in expected.items()):
        sys.exit(f"{name}: expected {key} in dataset_info.json to include {expected}.")
if "num_samples" in entry or any(key.endswith(("_url", "_file_name")) for key in entry):
    sys.exit(f"{name}: use a local dataset without sampling or remote sources.")
path = Path(entry.get("file_name", ""))
if path.is_absolute() or ".." in path.parts or not (root / path).is_file():
    sys.exit(f"{name}: expected a relative path to a training file, got {path}.")
rows = json.loads((root / path).read_text(encoding="utf-8"))
if not isinstance(rows, list):
    sys.exit(f"{path}: expected a JSON array.")
if len(rows) != 1000:
    sys.exit(f"{path}: expected exactly 1000 examples, found {len(rows)}.")
paths = set()
for i, row in enumerate(rows, 1):
    messages = row.get("messages", [])
    if [m.get("role") for m in messages] != ["user", "assistant"]:
        sys.exit(f"{path}, row {i}: expected a user question and an assistant answer.")
    question = messages[0].get("content", "")
    if not isinstance(question, str) or question.count("<video>") != 1:
        sys.exit(f"{path}, row {i}: include exactly one <video> in the question.")
    if not question.replace("<video>", "").strip():
        sys.exit(f"{path}, row {i}: empty question after removing <video>.")
    if not messages[1].get("content", "").strip():
        sys.exit(f"{path}, row {i}: empty assistant answer.")
    videos = row.get("videos")
    if not isinstance(videos, list) or len(videos) != 1:
        sys.exit(f"{path}, row {i}: expected one video.")
    video = Path(videos[0])
    if video.is_absolute() or ".." in video.parts or not (root / video).is_file():
        sys.exit(f"{path}, row {i}: invalid or missing video {video}.")
    paths.add(video)

# At 2 fps the native sampler needs at least four seconds for eight frames.
for video in paths:
    with av.open(str(root / video)) as clip:
        stream = clip.streams.video[0]
        if stream.frames < 8 or not stream.duration or stream.duration * stream.time_base < 4:
            sys.exit(f"{video}: need at least 8 frames and 4 seconds of video.")

if torch.cuda.device_count() != 1:
    sys.exit("Select exactly one training GPU with CUDA_VISIBLE_DEVICES.")
print(name)
PY
)

mkdir -p "$output"
output=$(cd "$output" && pwd)
export TOKENIZERS_PARALLELISM=false
echo "Training $dataset with $MODEL_DIR"
llamafactory-cli train "$here/train.yaml" \
    "model_name_or_path=$MODEL_DIR" "dataset=$dataset" \
    "dataset_dir=$data" "media_dir=$data" "output_dir=$output"

for file in adapter_model.safetensors adapter_config.json; do
    if [[ ! -s "$output/$file" ]]; then
        echo "Missing $output/$file. Check the training log." >&2
        exit 1
    fi
done
echo "LoRA adapter and training logs: $output"
