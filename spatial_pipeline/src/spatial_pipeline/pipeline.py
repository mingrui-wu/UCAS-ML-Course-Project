"""Named workflows composed from the existing capability functions."""

import logging
from pathlib import Path

from collections import Counter
from itertools import zip_longest
import time

from spatial_pipeline.config import PipelineConfig
from spatial_pipeline.export import export_object_metadata
from spatial_pipeline.modules.association import associate_objects
from spatial_pipeline.modules.captioner import describe_appearances, discover_objects
from spatial_pipeline.modules.dataloader import extract_keyframes, extract_tracking_frames, sample_frames
from spatial_pipeline.modules.depth import estimate_depth
from spatial_pipeline.modules.fuser import align_geometry, locate_objects
from spatial_pipeline.modules.pose import estimate_pose
from spatial_pipeline.modules.sam31 import InstancePrompt, geometry_observations, track_video, write_tracking_metadata
from spatial_pipeline.modules.segmenter import segment_objects


logger = logging.getLogger(__name__)


def run_pipeline(config: PipelineConfig) -> Path:
    """Select the workflow; the caller reserves its output directory."""
    if config.pipeline == "object_rgb":
        return run_object_rgb(config)
    if config.pipeline == "object_rgb_sam31":
        return run_object_rgb_sam31(config)
    raise ValueError(
        f"Unsupported pipeline: {config.pipeline!r}; available: object_rgb, object_rgb_sam31"
    )


def run_object_rgb(config: PipelineConfig) -> Path:
    """Annotate one RGB clip and return the completed metadata path."""
    if config.video_path is None:
        raise ValueError("Set video_path before running object_rgb")
    output = config.output_dir
    frames = _stage(extract_keyframes, config.video_path, output / "frames", config.keyframe_interval)
    depths = _stage(estimate_depth, frames.frames, output / "depth", config.depth)
    poses = _stage(estimate_pose, frames.frames, output / "pose", config.pose)
    geometries = _stage(align_geometry, depths, poses, config.fuser)
    phrases = _stage(discover_objects, frames.frames, config.captioner)
    observations = _stage(segment_objects, frames.frames, phrases, output / "masks", config.segmenter)
    observations = _stage(locate_objects, observations, geometries)
    objects = _stage(associate_objects, observations, config.association)
    return _stage(export_object_metadata, config, frames, geometries, phrases, observations, objects)


def run_object_rgb_sam31(config: PipelineConfig, sample_rates: tuple[int, int] | None = None) -> Path:
    """Annotate one RGB clip using native SAM 3.1 tracking identities."""
    if config.video_path is None or config.sam31 is None:
        raise ValueError("Set video_path and sam31 before running object_rgb_sam31")
    output = config.output_dir
    if sample_rates is None:
        frames = _stage(extract_keyframes, config.video_path, output / "frames", config.keyframe_interval)
        tracking = _stage(
            extract_tracking_frames, config.video_path, output / "tracking_frames", config.sam31.frame_interval,
        )
    else:
        frames, tracking = _stage(sample_frames, config.video_path, output, *sample_rates)
    rgb_times = {frame.frame_id: frame.timestamp_s for frame in tracking.frames}
    if any(rgb_times.get(frame.frame_id) != frame.timestamp_s for frame in frames.frames):
        raise ValueError("Geometry keyframes must match tracking source frame IDs and timestamps")

    phrases = {frame.frame_id: [] for frame in frames.frames}
    if config.sam31.prompts:
        concepts = _select_concepts([config.sam31.prompts], config.sam31.max_concepts)
    else:
        count = min(len(frames.frames), config.sam31.discovery_frames)
        sample_indices = [i * (len(frames.frames) - 1) // max(count - 1, 1) for i in range(count)]
        discovered = _stage(discover_objects, [frames.frames[i] for i in sample_indices], config.captioner)
        phrases.update(discovered)
        if config.captioner.prompt_name == "object_concepts_v1":
            concepts = _select_concepts(discovered.values(), config.sam31.max_concepts)
        else:
            concepts = _select_instances(discovered, config.sam31.max_concepts)
    if not concepts:
        raise ValueError("Qwen returned no trackable concepts. Check the discovery frames or set sam31.prompts.")
    logger.info("SAM 3.1 prompts: %s", [item.text if isinstance(item, InstancePrompt) else item
                                      for item in concepts])
    tracked = _stage(track_video, tracking, concepts, output / "masks", config.sam31)
    _stage(write_tracking_metadata, output, tracking, tracked)

    # Generate appearance phrases from localization-specific crops, independently of tracking prompts.
    descriptions = {}
    if config.sam31.describe_tracks:
        geometry_images = {frame.frame_id: frame.image_path for frame in frames.frames}
        samples = {}
        for track in tracked.tracks:
            candidates = [o for o in track.observations.values() if o.frame_id in geometry_images]
            if candidates:
                best = max(candidates, key=_box_area)
                samples[track.object_id] = (geometry_images[best.frame_id], best.box_xyxy)
        descriptions = _stage(describe_appearances, samples, config.captioner)

    depths = _stage(estimate_depth, frames.frames, output / "depth", config.depth)
    poses = _stage(estimate_pose, frames.frames, output / "pose", config.pose)
    geometries = _stage(align_geometry, depths, poses, config.fuser)
    observations, objects = geometry_observations(tracked.tracks, frames, descriptions)
    observations = _stage(locate_objects, observations, geometries)
    logger.info("Exporting %d tracks with geometry and %d keyframe observations", len(objects), len(observations))
    return _stage(export_object_metadata, config, frames, geometries, phrases, observations, objects)


def _select_concepts(per_frame, limit: int) -> tuple[str, ...]:
    counts = Counter()
    for concepts in per_frame:
        counts.update(dict.fromkeys((" ".join(concept.casefold().split()) for concept in concepts), 1))
    return tuple(concept for concept, _ in counts.most_common(limit))


def _select_instances(discovered: dict[int, list[str]], limit: int) -> tuple[InstancePrompt, ...]:
    """Keep a co-visible group for spatial relations, then cover other times."""
    generic = {"person", "people", "man", "woman", "building", "tree", "car", "boat",
               "bicycle", "lamp", "street lamp", "sign", "object"}
    people = {"person", "man", "woman", "boy", "girl", "pedestrian"}
    frames = {}
    for frame_id, phrases in discovered.items():
        choices = {}
        for phrase in phrases:
            key = " ".join(phrase.casefold().split())
            if key and key not in generic and not key.startswith(("people ", "group of ", "crowd ")):
                choices.setdefault(key, InstancePrompt(phrase, frame_id))
        if choices:
            frames[frame_id] = choices
    if not frames:
        return ()

    def scene_objects(choices):
        return sum(key.split()[0] not in people for key in choices)

    anchor = max(frames.values(), key=lambda choices: (scene_objects(choices), len(choices)))
    selected = dict(list(anchor.items())[:min(4, limit)])
    if len(selected) == limit:
        return tuple(selected.values())

    for round_candidates in zip_longest(*(list(choices.items()) for choices in frames.values())):
        for item in round_candidates:
            if item is not None:
                key, prompt = item
                selected.setdefault(key, prompt)
                if len(selected) == limit:
                    return tuple(selected.values())
    return tuple(selected.values())


def _box_area(observation) -> float:
    x0, y0, x1, y1 = observation.box_xyxy
    return (x1 - x0) * (y1 - y0)


def _stage(function, *args):
    """Log the boundary of an ordinary function call, without changing errors."""
    logger.info("Stage %s started", function.__name__)
    started = time.perf_counter()
    result = function(*args)
    logger.info("Stage %s completed in %.3f s", function.__name__, time.perf_counter() - started)
    return result
