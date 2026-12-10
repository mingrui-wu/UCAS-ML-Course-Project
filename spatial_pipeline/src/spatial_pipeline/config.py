"""Load pipeline settings without running models or association algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from spatial_pipeline.course_config import CourseConfig


@dataclass
class DepthConfig:
    method: str
    model_path: Path | None
    device: str


@dataclass
class PoseConfig:
    method: str
    model_path: Path | None
    device: str
    image_size: int
    num_scale_frames: int | None = None


@dataclass
class CaptionerConfig:
    method: str
    model_path: Path | None
    device: str
    prompt_name: str
    max_new_tokens: int


@dataclass
class SegmenterConfig:
    detector_method: str
    mask_method: str
    detector_model_path: Path | None
    mask_model_path: Path | None
    device: str
    box_threshold: float
    text_threshold: float


@dataclass
class FuserConfig:
    method: str
    params: dict[str, object]


@dataclass
class AssociationConfig:
    method: str
    params: dict[str, object]


@dataclass
class Sam31Config:
    model_path: Path | None
    device: str
    frame_interval: int
    max_objects: int
    max_concepts: int
    discovery_frames: int
    prompts: tuple[str, ...] = ()
    describe_tracks: bool = False


@dataclass
class PipelineConfig:
    """Settings for an RGB annotation workflow."""

    pipeline: str
    video_path: Path | None
    keyframe_interval: int
    output_dir: Path
    depth: DepthConfig
    pose: PoseConfig
    captioner: CaptionerConfig
    segmenter: SegmenterConfig | None
    fuser: FuserConfig
    association: AssociationConfig | None
    sam31: Sam31Config | None = None


def load_config(path: str | Path) -> PipelineConfig | CourseConfig:
    """Resolve paths relative to the YAML file without creating output files.

    Null video_path/model_path values mark unconfigured inputs. This function
    checks structure and types; capability entry points select supported methods.
    Geometry/association implementations check their own parameters. This loader does not
    check video contents, model files or device readiness.
    """
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)

    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")

    if "pipeline" not in values:
        raise ValueError("Missing configuration fields: pipeline")
    if values["pipeline"] in ("object_rgb", "object_rgb_sam31"):
        return _load_object_rgb(values, config_path)
    if values["pipeline"] == "course":
        from spatial_pipeline.course_config import load_course_config

        return load_course_config(values, config_path)
    raise ValueError(
        f"Unsupported pipeline: {values['pipeline']!r}; available: course, object_rgb, object_rgb_sam31"
    )


def _load_object_rgb(values: dict, config_path: Path) -> PipelineConfig:
    """Parse only this workflow's required fields and capability settings."""
    use_sam31 = values["pipeline"] == "object_rgb_sam31"
    fields = {
        "pipeline", "video_path", "keyframe_interval", "output_dir", "depth", "pose",
        "captioner", "fuser",
    }
    fields.update({"sam31"} if use_sam31 else {"segmenter", "association"})
    unknown = values.keys() - fields
    missing = fields - values.keys()
    if unknown:
        raise ValueError(f"Unknown configuration fields: {', '.join(map(str, unknown))}")
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(sorted(missing))}")

    interval = values["keyframe_interval"]
    if type(interval) is not int or interval <= 0:
        raise ValueError("keyframe_interval must be a positive integer")

    def section(name: str, fields: set[str], optional: tuple[str, ...] = ()) -> dict:
        block = values[name]
        if not isinstance(block, dict):
            raise ValueError(f"{name} must be a YAML mapping")
        unknown = block.keys() - fields - set(optional)
        missing = fields - block.keys()
        if unknown:
            raise ValueError(f"Unknown {name} fields: {', '.join(map(str, unknown))}")
        if missing:
            raise ValueError(f"Missing {name} fields: {', '.join(sorted(missing))}")
        return block

    depth = section("depth", {"method", "model_path", "device"})
    pose = section("pose", {"method", "model_path", "device", "image_size"}, ("num_scale_frames",))
    captioner = section("captioner", {"method", "model_path", "device", "prompt_name", "max_new_tokens"})
    fuser = section("fuser", {"method", "params"})
    if use_sam31:
        sam31 = section("sam31", {
            "model_path", "device", "frame_interval", "max_objects", "max_concepts", "discovery_frames",
        }, ("prompts", "describe_tracks"))
        segmenter = association = None
    else:
        sam31 = None
        segmenter = section("segmenter", {
            "detector_method", "mask_method", "detector_model_path", "mask_model_path",
            "device", "box_threshold", "text_threshold",
        })
        association = section("association", {"method", "params"})

    text_fields = [
        ("depth", depth, ("method", "device")),
        ("pose", pose, ("method", "device")),
        ("captioner", captioner, ("method", "device", "prompt_name")),
        ("fuser", fuser, ("method",)),
    ]
    if use_sam31:
        text_fields.append(("sam31", sam31, ("device",)))
    else:
        text_fields.extend((
            ("segmenter", segmenter, ("detector_method", "mask_method", "device")),
            ("association", association, ("method",)),
        ))
    for name, block, fields in text_fields:
        for field in fields:
            if not isinstance(block[field], str) or not block[field].strip():
                raise ValueError(f"{name}.{field} must be a non-empty string")
    for name, block in (("fuser", fuser), ("association", association)):
        if block is not None and not isinstance(block["params"], dict):
            raise ValueError(f"{name}.params must be a YAML mapping")
    for name, value in (
        ("pose.image_size", pose["image_size"]),
        ("captioner.max_new_tokens", captioner["max_new_tokens"]),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if "num_scale_frames" in pose:
        value = pose["num_scale_frames"]
        if type(value) is not int or value <= 0:
            raise ValueError("pose.num_scale_frames must be a positive integer when supplied")
    if segmenter is not None:
        for field in ("box_threshold", "text_threshold"):
            value = segmenter[field]
            if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"segmenter.{field} must be a finite number in [0, 1]")
    if sam31 is not None:
        for field in ("frame_interval", "max_objects", "max_concepts", "discovery_frames"):
            if type(sam31[field]) is not int or sam31[field] <= 0:
                raise ValueError(f"sam31.{field} must be a positive integer")
        if interval % sam31["frame_interval"]:
            raise ValueError("keyframe_interval must be a multiple of sam31.frame_interval")
        prompts = sam31.get("prompts", [])
        if not isinstance(prompts, list) or any(type(p) is not str or not p.strip() for p in prompts):
            raise ValueError("sam31.prompts must be a list of non-empty concept strings")
        if len(prompts) > sam31["max_concepts"]:
            raise ValueError("sam31.prompts exceeds sam31.max_concepts")
        if type(sam31.get("describe_tracks", False)) is not bool:
            raise ValueError("sam31.describe_tracks must be a boolean")

    def resolve_path(value: str, field: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty path string")
        return (config_path.parent / Path(value).expanduser()).resolve()

    def model_path(block: dict, name: str, field: str = "model_path") -> Path | None:
        value = block[field]
        return None if value is None else resolve_path(value, f"{name}.{field}")

    video_path = values["video_path"]
    return PipelineConfig(
        pipeline=values["pipeline"],
        video_path=None if video_path is None else resolve_path(video_path, "video_path"),
        keyframe_interval=interval,
        output_dir=resolve_path(values["output_dir"], "output_dir"),
        depth=DepthConfig(
            method=depth["method"],
            model_path=model_path(depth, "depth"),
            device=depth["device"],
        ),
        pose=PoseConfig(
            method=pose["method"], model_path=model_path(pose, "pose"),
            device=pose["device"], image_size=pose["image_size"],
            num_scale_frames=pose.get("num_scale_frames"),
        ),
        captioner=CaptionerConfig(
            method=captioner["method"], model_path=model_path(captioner, "captioner"),
            device=captioner["device"], prompt_name=captioner["prompt_name"],
            max_new_tokens=captioner["max_new_tokens"],
        ),
        segmenter=None if segmenter is None else SegmenterConfig(
            detector_method=segmenter["detector_method"], mask_method=segmenter["mask_method"],
            detector_model_path=model_path(segmenter, "segmenter", "detector_model_path"),
            mask_model_path=model_path(segmenter, "segmenter", "mask_model_path"),
            device=segmenter["device"], box_threshold=segmenter["box_threshold"],
            text_threshold=segmenter["text_threshold"],
        ),
        fuser=FuserConfig(method=fuser["method"], params=fuser["params"]),
        association=None if association is None else AssociationConfig(
            method=association["method"], params=association["params"],
        ),
        sam31=None if sam31 is None else Sam31Config(
            model_path=model_path(sam31, "sam31"), device=sam31["device"],
            frame_interval=sam31["frame_interval"], max_objects=sam31["max_objects"],
            max_concepts=sam31["max_concepts"], discovery_frames=sam31["discovery_frames"],
            prompts=tuple(prompts),
            describe_tracks=sam31.get("describe_tracks", False),
        ),
    )
