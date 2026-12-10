"""Qwen2.5-VL object-phrase discovery for saved RGB keyframes."""

import json
from importlib.resources import files
from pathlib import Path
import re

from PIL import Image

from spatial_pipeline.config import CaptionerConfig
from spatial_pipeline.contracts import Frame


def discover_objects(
    frames: list[Frame],
    config: CaptionerConfig,
) -> dict[int, list[str]]:
    """Discover appearance phrases for each frame with one locally loaded model.

    The named prompt must request one flat JSON string array. A malformed
    response raises instead of being treated as an empty discovery result.
    """
    if config.method != "qwen2_5_vl":
        raise ValueError(
            f"Unsupported captioner method: {config.method!r}; available: qwen2_5_vl"
        )
    return _discover_qwen(frames, config)


def _discover_qwen(frames: list[Frame], config: CaptionerConfig) -> dict[int, list[str]]:
    """Load Qwen2.5-VL once and normalize its per-frame JSON responses."""
    samples = {frame.frame_id: (frame.image_path, None) for frame in frames}
    return _qwen_phrases(samples, config, config.prompt_name, "List the objects in this image.")


def describe_appearances(
    samples: dict[str, tuple[Path, tuple[float, float, float, float]]],
    config: CaptionerConfig,
) -> dict[str, str]:
    """Describe one localized instance per crop with the same Qwen backend."""
    predictions = _qwen_phrases(
        samples, config, "object_track_appearance_v1",
        "Describe the visible appearance of the main object in this crop.",
    )
    return {key: phrases[0] for key, phrases in predictions.items() if phrases}


def _qwen_phrases(samples, config: CaptionerConfig, prompt_name: str, request_text: str) -> dict:
    if not samples:
        return {}
    if config.method != "qwen2_5_vl":
        raise ValueError(f"Unsupported captioner method: {config.method!r}")
    system_prompt = _load_prompt(prompt_name)
    if config.model_path is None:
        raise ValueError("Set captioner.model_path to a local Qwen2.5-VL model directory")

    model_path = Path(config.model_path).expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"captioner.model_path must be a model directory: {model_path}")

    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
        RepetitionPenaltyLogitsProcessor,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype="auto",
        local_files_only=True,
    ).to(config.device)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, use_fast=False,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": request_text},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    results = {}
    for sample_id, (image_path, box) in samples.items():
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if box is not None:
            image = image.crop(box)
        inputs = processor(
            text=[prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(config.device)
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            # Penalize generated tokens only, preserving the prompt vocabulary.
            repetition_penalty=1.0,
            logits_processor=[RepetitionPenaltyLogitsProcessor(
                1.15, prompt_ignore_length=inputs.input_ids.shape[1],
            )],
        )
        generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        response = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        results[sample_id] = _parse_phrases(response, sample_id)
    return results


def _load_prompt(name: str) -> str:
    """Read a named UTF-8 prompt bundled with the package."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
        raise ValueError("captioner.prompt_name must contain only letters, digits, _ or -")
    prompt = files("spatial_pipeline").joinpath("prompts").joinpath(f"{name}.txt").read_text(
        encoding="utf-8",
    ).strip()
    if not prompt:
        raise ValueError(f"Prompt {name!r} is empty")
    return prompt


def _parse_phrases(response: str, frame_id: int | str) -> list[str]:
    """Read a flat JSON array, optionally in one complete Markdown code fence."""
    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
        response.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced is not None:
        response = fenced.group(1)
    try:
        phrases = json.loads(response)
    except json.JSONDecodeError as error:
        raise ValueError(f"Qwen2.5-VL returned invalid JSON for frame {frame_id}") from error
    if not isinstance(phrases, list) or any(type(item) is not str for item in phrases):
        raise ValueError(f"Qwen2.5-VL must return a JSON string array for frame {frame_id}")

    normalized = [item.strip() for item in phrases]
    if any(not item for item in normalized):
        raise ValueError(f"Qwen2.5-VL returned an empty phrase for frame {frame_id}")
    return list(dict.fromkeys(normalized))
