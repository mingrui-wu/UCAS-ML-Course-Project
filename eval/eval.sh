#!/usr/bin/env bash
set -euo pipefail
# Usage: bash eval.sh --data /path/to/val [--adapter /path/to/adapter]

# Gemini mounts the model either directly or in a subdirectory.
if [[ -z ${MODEL_DIR:-} ]]; then
    for root in "${GEMINI_PRETRAIN:-}" "${GEMINI_PRETRAIN2:-}" "${GEMINI_PRETRAIN3:-}" \
                /gemini/pretrain{,2,3} /gemini/predata{,2,3}; do
        [[ -d "$root" ]] || continue
        for path in "$root" "$root/Qwen2.5-VL-3B-Instruct" "$root"/*; do
            if [[ -f "$path/config.json" ]]; then
                MODEL_DIR=$path
                break 2
            fi
        done
    done
fi

output_root=${GEMINI_DATA_OUT:-.}
if [[ -z ${GEMINI_DATA_OUT:-} && -d /gemini/output ]]; then
    output_root=/gemini/output
fi
export MODEL_DIR
export OUTPUT_DIR=${OUTPUT_DIR:-"$output_root/results"}
exec python "$(dirname "$0")/eval.py" "$@"
