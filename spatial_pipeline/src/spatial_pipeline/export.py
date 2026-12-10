"""Write the final object annotation metadata for one pipeline run."""

import json
from pathlib import Path

from spatial_pipeline.config import PipelineConfig
from spatial_pipeline.contracts import (
    FrameGeometry,
    FrameSet,
    ObjectObservation,
    ObjectRecord,
)


def export_object_metadata(
    config: PipelineConfig,
    frames: FrameSet,
    geometries: list[FrameGeometry],
    phrases: dict[int, list[str]],
    observations: list[ObjectObservation],
    objects: list[ObjectRecord],
) -> Path:
    """Export one completed ``object_rgb`` run without rewriting its assets."""
    output_dir = config.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output_dir must exist: {output_dir}")
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        raise FileExistsError(f"metadata.json already exists: {metadata_path}")

    frame_by_id = _by_id(frames.frames, "frame", lambda item: item.frame_id)
    geometry_by_id = _by_id(geometries, "geometry", lambda item: item.frame_id)
    if frame_by_id.keys() != geometry_by_id.keys() or frame_by_id.keys() != phrases.keys():
        raise ValueError("frames, geometries, and phrases must cover the same frame IDs")

    observation_by_id = _by_id(
        observations, "observation", lambda item: item.observation_id,
    )
    for observation in observations:
        if observation.frame_id not in frame_by_id:
            raise ValueError(f"observation {observation.observation_id} has an unknown frame_id")

    _by_id(objects, "object", lambda item: item.object_id)
    object_observation_ids = [
        observation_id
        for record in objects
        for observation_id in record.observation_ids
    ]
    if len(object_observation_ids) != len(set(object_observation_ids)):
        raise ValueError("each observation must belong to exactly one object")
    if set(object_observation_ids) != set(observation_by_id):
        raise ValueError("objects must reference every observation exactly once")

    def asset_path(path: Path) -> str:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"output asset does not exist: {resolved}")
        try:
            return resolved.relative_to(output_dir).as_posix()
        except ValueError as error:
            raise ValueError(f"output asset is outside output_dir: {resolved}") from error

    payload = {
        "schema_version": 1,
        "pipeline": config.pipeline,
        "geometry": {
            "camera_axes": "right/down/forward",
            "depth": "z-depth",
            "pose": "T_world_from_camera (camera-to-world, C2W)",
            "units": "model-estimated metres; not calibrated against ground truth",
            "position_world": "visible surface centroid",
            "fuser_method": config.fuser.method,
        },
        "frames": [
            {
                "frame_id": frame.frame_id,
                "timestamp_s": frame.timestamp_s,
                "image_path": asset_path(frame.image_path),
                "depth_path": asset_path(geometry_by_id[frame.frame_id].depth_path),
                "intrinsics": geometry_by_id[frame.frame_id].intrinsics,
                "T_world_from_camera": geometry_by_id[frame.frame_id].T_world_from_camera,
                "phrases": phrases[frame.frame_id],
            }
            for frame in frames.frames
        ],
        "observations": [
            {
                "observation_id": observation.observation_id,
                "frame_id": observation.frame_id,
                "phrase": observation.phrase,
                "box_xyxy": observation.box_xyxy,
                "mask_path": asset_path(observation.mask_path),
                "position_world": observation.position_world,
                **({"timestamp_s": frame_by_id[observation.frame_id].timestamp_s}
                   if config.pipeline == "object_rgb_sam31" else {}),
            }
            for observation in observations
        ],
        "objects": [
            {
                "object_id": record.object_id,
                "observation_ids": record.observation_ids,
                **({"semantic_concept": record.semantic_concept,
                    "appearance_description": record.appearance_description}
                   if record.semantic_concept is not None else {}),
                **({"instance_prompt": record.instance_prompt,
                    "discovery_frame_id": record.discovery_frame_id,
                    "reference_eligible": record.reference_eligible}
                   if record.instance_prompt is not None else {}),
            }
            for record in objects
        ],
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with metadata_path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.write("\n")
    return metadata_path


def _by_id(items: list, kind: str, key) -> dict:
    result = {key(item): item for item in items}
    if len(result) != len(items):
        raise ValueError(f"{kind} IDs must be unique")
    return result
