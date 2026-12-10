"""Student-facing course configuration built from the existing clip settings."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from spatial_pipeline.config import PipelineConfig, _load_object_rgb
from spatial_pipeline.qa.config import QAConfig


@dataclass
class CourseConfig:
    pipeline: str
    input_dir: Path
    output_dir: Path
    model_root: Path
    device: str
    clip_duration_s: float
    tracking_fps: int
    geometry_fps: int
    perception: PipelineConfig
    qa: QAConfig


def load_course_config(values: dict, path: Path) -> CourseConfig:
    required = {"input_dir", "output_dir", "model_root", "device"}
    models = {"depth", "pose", "captioner", "sam31", "fuser"}
    supported = required | models | {
        "pipeline", "clip_duration_s", "tracking_fps", "geometry_fps",
        "max_instance_prompts", "discovery_frames", "qa",
    }
    missing, unknown = required - values.keys(), values.keys() - supported
    if missing or unknown:
        raise ValueError(f"Invalid course configuration. Missing: {sorted(missing)}. Unknown: {sorted(unknown)}.")
    for key in required:
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    input_dir, output, model_root = (
        (path.parent / Path(values[key]).expanduser()).resolve()
        for key in ("input_dir", "output_dir", "model_root")
    )
    if input_dir == output or output in input_dir.parents:
        raise ValueError("input_dir must be outside output_dir")
    device = values["device"]
    tracking, geometry = values.get("tracking_fps", 5), values.get("geometry_fps", 1)
    if (type(tracking) is not int or type(geometry) is not int
        or tracking <= 0 or geometry <= 0 or tracking % geometry):
        raise ValueError("tracking_fps must be a positive integer multiple of geometry_fps")
    duration = values.get("clip_duration_s", 30)
    if type(duration) not in (int, float) or not isfinite(duration) or duration <= 0:
        raise ValueError("clip_duration_s must be a positive finite number")
    defaults = {
        "pipeline": "object_rgb_sam31",
        "video_path": None,
        "output_dir": str(output),
        "keyframe_interval": tracking // geometry,
        "depth": {"method": "moge_v2", "model_path": str(model_root / "moge-2-vitl/model.pt"), "device": device},
        "pose": {"method": "da3_nested", "model_path": str(model_root / "da3-nested-giant-large-1.1"),
                 "device": device, "image_size": 504},
        "captioner": {"method": "qwen2_5_vl", "model_path": str(model_root / "qwen2.5-vl-7b-instruct"),
                      "device": device, "prompt_name": "object_appearance_v1", "max_new_tokens": 192},
        "sam31": {"model_path": str(model_root / "sam3.1/sam3.1_multiplex.pt"), "device": device,
                  "frame_interval": 1, "max_objects": 64,
                  "max_concepts": values.get("max_instance_prompts", 8),
                  "discovery_frames": values.get("discovery_frames", 5)},
        "fuser": {"method": "direct", "params": {}},
    }
    for key in models:
        overrides = values.get(key, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{key} must be a YAML mapping")
        defaults[key].update(overrides)
    qa = values.get("qa", {})
    if not isinstance(qa, dict):
        raise ValueError("qa must be a YAML mapping")
    return CourseConfig(
        "course", input_dir, output, model_root, device, float(duration), tracking, geometry,
        _load_object_rgb(defaults, path), QAConfig(**qa),
    )
