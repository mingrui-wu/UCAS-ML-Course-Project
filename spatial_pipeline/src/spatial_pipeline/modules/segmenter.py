"""Grounding DINO best-box detection followed by SAM box segmentation."""

from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from spatial_pipeline.config import SegmenterConfig
from spatial_pipeline.contracts import Frame, ObjectObservation


def segment_objects(
    frames: list[Frame],
    phrases: dict[int, list[str]],
    mask_dir: str | Path,
    config: SegmenterConfig,
) -> list[ObjectObservation]:
    """Detect one box per appearance phrase and save its SAM mask.

    Grounding DINO selects the highest-scoring box that passes the configured
    thresholds for each phrase. SAM then processes all selected boxes from a
    frame with a single image embedding. Masks are boolean NPY arrays on the
    original RGB grid. No cross-phrase NMS or mask subtraction is applied.
    """
    _check_methods(config)
    if not frames:
        return []
    _check_phrases(frames, phrases)
    if not any(phrases.get(frame.frame_id) for frame in frames):
        return []

    mask_dir = Path(mask_dir).expanduser().resolve()
    if mask_dir.exists() and any(mask_dir.iterdir()):
        raise FileExistsError(f"mask_dir must be empty: {mask_dir}")

    detector_processor, detector_model, sam_processor, sam_model, torch = _load_models(config)
    observations: list[ObjectObservation] = []
    for frame in frames:
        frame_phrases = phrases.get(frame.frame_id, [])
        if not frame_phrases:
            continue
        with Image.open(frame.image_path) as source:
            image = source.convert("RGB")
        candidates = _detect_best_boxes(
            image,
            frame.frame_id,
            frame_phrases,
            detector_processor,
            detector_model,
            torch,
            config,
        )
        if not candidates:
            continue
        masks = _segment_boxes(image, [box for _, _, box in candidates], sam_processor, sam_model, torch)
        for (phrase_index, phrase, box), mask in zip(candidates, masks, strict=True):
            if not mask.any():
                warnings.warn(
                    f"SAM produced an empty mask for frame {frame.frame_id}, phrase {phrase!r}",
                    stacklevel=2,
                )
                continue
            if not observations:
                mask_dir.mkdir(parents=True, exist_ok=True)
            observation_id = f"frame_{frame.frame_id:06d}_phrase_{phrase_index:03d}"
            mask_path = mask_dir / f"{observation_id}.npy"
            with mask_path.open("xb") as stream:
                np.save(stream, mask, allow_pickle=False)
            observations.append(
                ObjectObservation(
                    observation_id=observation_id,
                    frame_id=frame.frame_id,
                    phrase=phrase,
                    box_xyxy=box,
                    mask_path=mask_path,
                )
            )
    return observations


def _check_methods(config: SegmenterConfig) -> None:
    if config.detector_method != "grounding_dino":
        raise ValueError(
            f"Unsupported detector method: {config.detector_method!r}; available: grounding_dino"
        )
    if config.mask_method != "sam":
        raise ValueError(f"Unsupported mask method: {config.mask_method!r}; available: sam")


def _check_phrases(frames: list[Frame], phrases: dict[int, list[str]]) -> None:
    frame_ids = [frame.frame_id for frame in frames]
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("frame_id must be unique")
    missing = set(frame_ids) - phrases.keys()
    if missing:
        raise ValueError(f"phrases are missing frame IDs: {sorted(missing)}")
    unknown = phrases.keys() - set(frame_ids)
    if unknown:
        raise ValueError(f"phrases contain frame IDs not present in frames: {sorted(unknown)}")
    for frame_id, values in phrases.items():
        if not isinstance(values, list) or any(not isinstance(item, str) or not item.strip() for item in values):
            raise ValueError(f"phrases[{frame_id}] must be a list of non-empty strings")


def _load_models(config: SegmenterConfig):
    """Load the two configured local models exactly once for this call."""
    detector_path = _local_model_dir(config.detector_model_path, "segmenter.detector_model_path")
    mask_path = _local_model_dir(config.mask_model_path, "segmenter.mask_model_path")

    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

    detector_processor = AutoProcessor.from_pretrained(detector_path, local_files_only=True)
    detector_model = (
        AutoModelForZeroShotObjectDetection.from_pretrained(detector_path, local_files_only=True)
        .to(config.device)
        .eval()
    )
    sam_processor = SamProcessor.from_pretrained(mask_path, local_files_only=True)
    sam_model = SamModel.from_pretrained(mask_path, local_files_only=True).to(config.device).eval()
    return detector_processor, detector_model, sam_processor, sam_model, torch


def _local_model_dir(path: Path | None, field: str) -> Path:
    if path is None:
        raise ValueError(f"Set {field} to a local Hugging Face model directory")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {resolved}")
    return resolved


def _detect_best_boxes(
    image: Image.Image,
    frame_id: int,
    phrases: list[str],
    processor,
    model,
    torch,
    config: SegmenterConfig,
) -> list[tuple[int, str, tuple[float, float, float, float]]]:
    """Return at most one thresholded DINO box for every supplied phrase."""
    candidates = []
    for phrase_index, phrase in enumerate(phrases):
        inputs = processor(images=image, text=[[phrase]], return_tensors="pt").to(config.device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs,
            threshold=config.box_threshold,
            text_threshold=config.text_threshold,
            target_sizes=[(image.height, image.width)],
        )[0]
        if len(result["boxes"]) == 0:
            warnings.warn(
                f"No Grounding DINO box for frame {frame_id}, phrase {phrase!r}",
                stacklevel=2,
            )
            continue
        best_index = int(result["scores"].argmax().item())
        box = tuple(float(value) for value in result["boxes"][best_index].tolist())
        candidates.append((phrase_index, phrase, box))
    return candidates


def _segment_boxes(image: Image.Image, boxes, processor, model, torch) -> list[np.ndarray]:
    """Create one original-grid boolean mask per box from a shared image embedding."""
    inputs = processor(images=image, input_boxes=[[list(box) for box in boxes]], return_tensors="pt").to(
        model.device
    )
    with torch.inference_mode():
        image_embeddings = model.get_image_embeddings(inputs["pixel_values"])
        outputs = model(
            image_embeddings=image_embeddings,
            input_boxes=inputs["input_boxes"],
            multimask_output=False,
        )
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0]
    if masks.shape[0] != len(boxes):
        raise RuntimeError("SAM returned a different number of masks than input boxes")
    return [mask[0].numpy().astype(np.bool_, copy=False) for mask in masks]
