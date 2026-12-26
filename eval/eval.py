"""Evaluate Qwen2.5-VL on course videos, optionally with a LoRA adapter."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import torch
from peft import PeftModel
from transformers import (
    AutoProcessor,
    GenerationConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from score import score

BATCH_SIZE = 4
FRAMES = 8
MAX_PIXELS = 263424


def prepare_video(processor, path):
    """Sample the entire clip once, using the same indices as LLaMA-Factory."""
    frames = []
    timestamps = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path}: no video stream found.")
        stream = container.streams.video[0]
        stream.thread_count = 2
        duration = float((stream.duration or 0) * stream.time_base)
        if (stream.frames, stream.average_rate, duration) != (450, 15, 30):
            raise ValueError(f"{path}: expected a 30-second course clip at 15 FPS.")
        indices = np.linspace(0, stream.frames - 1, FRAMES).astype(np.int32)
        scale = min(1.0, math.sqrt(MAX_PIXELS / (stream.width * stream.height)))
        size = int(stream.width * scale), int(stream.height * scale)
        for i, frame in enumerate(container.decode(stream)):
            if frame.is_corrupt or frame.time is None:
                raise ValueError(f"{path}: invalid frame or timestamp at frame {i}.")
            timestamps.append(frame.time)
            if i in indices:
                frames.append(frame.to_image().resize(size))
    if len(timestamps) != 450 or not np.allclose(
        np.array(timestamps) - timestamps[0], np.arange(450) / 15, atol=1e-6, rtol=0
    ):
        raise ValueError(f"{path}: expected 450 evenly spaced frames at 15 FPS.")
    if len(frames) != FRAMES:
        raise ValueError(f"{path}: could not decode all {FRAMES} sampled frames.")

    video = processor.video_processor
    inputs = video(videos=[frames], do_sample_frames=False, return_tensors="pt")
    grid = inputs["video_grid_thw"][0]
    if grid[0] * video.temporal_patch_size != FRAMES:
        raise ValueError(f"{path}: processor changed the number of sampled frames.")
    if grid[1] * grid[2] * video.patch_size**2 > MAX_PIXELS:
        raise ValueError(f"{path}: processed frame exceeds the pixel budget.")
    # Qwen's temporal positions refer to groups of sampled frames.
    seconds = video.temporal_patch_size * duration / FRAMES
    return inputs["pixel_values_videos"].bfloat16(), grid, seconds


def prompt(processor, question, task, tokens):
    if task == "T1":
        instruction = (
            "Answer with a single non-negative number in meters.\n"
            "Do not include units or explanations."
        )
    else:
        instruction = (
            "Answer with exactly one of the listed options.\n"
            "Do not include any explanation."
        )
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": question + "\n" + instruction},
            ],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if text.count("<|video_pad|>") != 1:
        raise ValueError("Expected one video placeholder in the Qwen chat template.")
    return text.replace("<|video_pad|>", "<|video_pad|>" * tokens)


def prepare_batch(processor, rows, cache):
    pixels, grids, seconds = zip(*(cache[row["video_path"]] for row in rows))
    merge_size = processor.video_processor.merge_size
    texts = [
        prompt(
            processor, row["question"], row["task"], int(grid.prod()) // merge_size**2
        )
        for row, grid in zip(rows, grids)
    ]
    inputs = processor.tokenizer(
        texts, padding=True, add_special_tokens=False, return_tensors="pt"
    )
    # Newer Qwen processors use modality IDs to build 3D video positions.
    if "mm_token_type_ids" in processor.model_input_names:
        types = processor.create_mm_token_type_ids(inputs["input_ids"].tolist())
        inputs["mm_token_type_ids"] = torch.tensor(types, dtype=torch.long)
    inputs["pixel_values_videos"] = torch.cat(pixels)
    inputs["video_grid_thw"] = torch.stack(grids)
    inputs["second_per_grid_ts"] = list(seconds)
    return inputs


@torch.inference_mode()
def predict(model_dir, adapter, data, rows, output):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda",
        local_files_only=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        model_dir, use_fast=True, local_files_only=True
    )
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=32,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    cache = {}
    predictions = []
    with output.open("x", encoding="utf-8") as file:
        for start in range(0, len(rows), BATCH_SIZE):
            group = rows[start : start + BATCH_SIZE]
            for row in group:
                path = row["video_path"]
                if path not in cache:
                    cache[path] = prepare_video(processor, data / path)
            inputs = prepare_batch(processor, group, cache)
            inputs = {
                k: v.to(model.device) if torch.is_tensor(v) else v
                for k, v in inputs.items()
            }
            result = model.generate(**inputs, generation_config=generation)
            generated = result[:, inputs["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for row, text in zip(group, texts, strict=True):
                record = {"id": row["id"], "task": row["task"], "prediction": text}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                predictions.append(record)
            file.flush()
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Validation directory")
    parser.add_argument(
        "--adapter", type=Path, help="Directory of a trained LoRA adapter"
    )
    args = parser.parse_args()
    model_dir = Path(os.environ.get("MODEL_DIR", ""))
    if not os.environ.get("MODEL_DIR") or not (model_dir / "config.json").is_file():
        parser.error("Set MODEL_DIR to the mounted Qwen2.5-VL-3B-Instruct directory.")
    if args.adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (args.adapter / name).is_file():
                parser.error(f"Missing {args.adapter / name}")

    qa = args.data / "qa_pairs.json"
    if not qa.is_file():
        parser.error(f"Missing {qa}. Pass the validation directory with --data.")
    items = json.loads(qa.read_text(encoding="utf-8"), parse_float=str)
    if len({item["id"] for item in items}) != len(items):
        parser.error("Duplicate ID in qa_pairs.json.")
    if {item["task"] for item in items} != {"T1", "T2", "T3", "T4"}:
        parser.error("Expected all four tasks T1, T2, T3 and T4 in qa_pairs.json.")
    rows = [
        {k: item[k] for k in ("id", "task", "question", "video_path")} for item in items
    ]
    for row in rows:
        path = Path(row["video_path"])
        if path.is_absolute() or ".." in path.parts or not (args.data / path).is_file():
            parser.error(f"{row['id']}: invalid or missing video {path}.")

    counts = Counter(row["task"] for row in rows)
    videos = {row["video_path"] for row in rows}
    print(f"Loaded {len(rows)} questions from {len(videos)} videos.")
    print(" | ".join(f"{task}: {counts[task]}" for task in sorted(counts)), flush=True)

    mode = "lora" if args.adapter else "base"
    root = Path(os.environ.get("OUTPUT_DIR", "results"))
    folder = root / mode
    if folder.exists():
        parser.error(
            f"Results directory already exists: {folder}. Choose a new OUTPUT_DIR."
        )
    root.mkdir(parents=True, exist_ok=True)
    # Publish both files together only after inference and scoring succeed.
    with TemporaryDirectory(dir=root, prefix=f".{mode}-") as tmp:
        pending = Path(tmp)
        predictions = predict(
            model_dir, args.adapter, args.data, rows, pending / "predictions.jsonl"
        )
        scores = score(items, predictions)
        (pending / "metrics.json").write_text(
            json.dumps(scores, indent=2) + "\n", encoding="utf-8"
        )
        pending.rename(folder)

    for name, value in scores.items():
        print(f"{name}: {value:.1%}")


if __name__ == "__main__":
    main()
