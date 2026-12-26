#!/usr/bin/env bash
set -euo pipefail
# Usage: bash eval.sh --data /path/to/val [--adapter /path/to/adapter]

entry=$(dirname "$0")/eval.py
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec python "$entry" "$@"
fi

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
export MODEL_DIR
export OUTPUT_DIR=${OUTPUT_DIR:-"$output_root/results"}
exec python "$entry" "$@"
