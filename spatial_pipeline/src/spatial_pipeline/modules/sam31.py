"""SAM 3.1 Object Multiplex video tracking with source-frame correspondence."""

from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import wraps
import inspect
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from spatial_pipeline.config import Sam31Config
from spatial_pipeline.contracts import FrameSet, ObjectObservation, ObjectRecord


@dataclass
class InstancePrompt:
    text: str
    frame_id: int


@dataclass
class SamTrack:
    object_id: str
    concept: str
    native_id: int
    observations: dict[int, ObjectObservation] = field(default_factory=dict)
    prompt: InstancePrompt | None = None
    reference_eligible: bool | None = None


@dataclass
class TrackingResult:
    tracks: list[SamTrack]
    duplicates: list[dict[str, str]]
    passes: list[dict]
    runtime: dict = field(default_factory=dict)


def track_video(
    frames: FrameSet, concepts: tuple[str | InstancePrompt, ...], masks_dir: Path, config: Sam31Config,
) -> TrackingResult:
    """Run the official Object Multiplex predictor with a local 3.1 checkpoint."""
    if config.model_path is None or not config.model_path.is_file():
        raise FileNotFoundError(
            "Set sam31.model_path to the official facebook/sam3.1 sam3.1_multiplex.pt checkpoint"
        )
    import torch

    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SAM 3.1 video tracking requires an available CUDA device")
    with torch.cuda.device(device), ExitStack() as cleanup:
        # Meta enables TF32 process-wide during import and predictor setup.
        # Restore it before the course pipeline initializes its other models.
        for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
            cleanup.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(config.model_path),
            max_num_objects=config.max_objects,
            use_fa3=False,  # Use SDPA on Ada (RTX 4090).
            compile=False,
            async_loading_frames=False,
        )
        # The pinned predictor enters CUDA autocast in its constructor.
        # Its shutdown clears state but does not restore that context.
        cleanup.callback(predictor.bf16_context.__exit__, None, None, None)
        cleanup.callback(predictor.shutdown)
        _allow_default_state_offload_argument(predictor.model)
        # The upstream 16-frame grounding batch exceeds 24 GiB during
        # mask-head inference on the course machine's RTX 4090.
        predictor.model.batched_grounding_batch_size = 4
        predictor.model.postprocess_batch_size = 4
        result = track_concepts(predictor, frames, concepts, masks_dir)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result.runtime = {
            "elapsed_seconds": elapsed,
            "effective_fps": len(frames.frames) / elapsed,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu": torch.cuda.get_device_name(),
            "grounding_batch_size": predictor.model.batched_grounding_batch_size,
            "postprocess_batch_size": predictor.model.postprocess_batch_size,
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
        }
    return result


def _allow_default_state_offload_argument(model) -> None:
    """Adapt the pinned base session API to Multiplex's narrower init_state."""
    original = model.init_state
    if "offload_state_to_cpu" in inspect.signature(original).parameters:
        return

    @wraps(original)
    def compatible_init_state(*args, offload_state_to_cpu=False, **kwargs):
        if offload_state_to_cpu:
            raise ValueError("The SAM 3.1 Multiplex model does not support CPU state offload")
        return original(*args, **kwargs)

    model.init_state = compatible_init_state


def track_concepts(predictor, frames: FrameSet, concepts: tuple[str | InstancePrompt, ...],
                   masks_dir: Path) -> TrackingResult:
    """Propagate from each instance's discovery frame, retaining SAM's native identities."""
    frames_by_index = frames.frames
    if not frames_by_index or not concepts:
        raise ValueError("Tracking needs at least one sampled frame and one concept")
    if any(left.frame_id >= right.frame_id or left.timestamp_s > right.timestamp_s
           for left, right in zip(frames_by_index, frames_by_index[1:])):
        raise ValueError("Tracking frames must follow source presentation order")
    resource_dir = frames_by_index[0].image_path.parent
    if any(frame.image_path != resource_dir / f"{index:06d}.jpg"
           for index, frame in enumerate(frames_by_index)):
        raise ValueError("Tracking images must be contiguous numbered JPEGs in one directory")
    if set(resource_dir.glob("*.jpg")) != {f.image_path for f in frames_by_index}:
        raise ValueError("Tracking directory must contain exactly the sampled JPEGs")
    with Image.open(frames_by_index[0].image_path) as image:
        size = (image.height, image.width)
    masks_dir.mkdir(parents=True, exist_ok=False)

    session_id = predictor.handle_request({
        "type": "start_session", "resource_path": str(resource_dir),
        "offload_video_to_cpu": True,
    })["session_id"]
    tracks = []
    passes = []
    tracking_indices = {frame.frame_id: i for i, frame in enumerate(frames_by_index)}
    try:
        for pass_index, prompt in enumerate(concepts):
            instance = prompt if isinstance(prompt, InstancePrompt) else None
            concept = instance.text if instance else prompt
            anchor = tracking_indices[instance.frame_id] if instance else 0
            def add_prompt():
                return predictor.handle_request({
                    "type": "add_prompt", "session_id": session_id, "frame_index": anchor, "text": concept,
                })

            def propagate(direction):
                return predictor.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session_id,
                    "propagation_direction": direction, "start_frame_index": anchor,
                    "evict_cached_frame_outputs": True,
                })

            if pass_index:
                predictor.handle_request({"type": "reset_session", "session_id": session_id})
            start = time.perf_counter()
            prompted = add_prompt()
            pass_tracks: dict[tuple[str, int], SamTrack] = {}
            seen = set()

            def save(stream, mapping, prefix):
                for response in stream:
                    index = int(response["frame_index"])
                    if not 0 <= index < len(frames_by_index) or index in seen:
                        raise ValueError(f"Invalid or repeated SAM frame index {index}")
                    seen.add(index)
                    frame_id = frames_by_index[index].frame_id
                    for native_id, mask in _masks(response["outputs"], size).items():
                        rows, cols = np.nonzero(mask)
                        key = mapping.get(native_id, (prefix, native_id))
                        if key not in pass_tracks:
                            track_id = f"sam31_{pass_index + 1:02d}_{key[0]}{key[1]:05d}"
                            pass_tracks[key] = SamTrack(track_id, concept, key[1], prompt=instance)
                        track = pass_tracks[key]
                        observation_id = f"{track.object_id}_f{frame_id:06d}"
                        mask_path = masks_dir / f"{observation_id}.png"
                        Image.fromarray(mask).save(mask_path, optimize=False)
                        track.observations[frame_id] = ObjectObservation(
                            observation_id, frame_id, concept,
                            (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1),
                            mask_path,
                        )

            save(propagate("forward"), {}, "")
            anchor_id = frames_by_index[anchor].frame_id
            anchor_matches = [key[1] for key, track in pass_tracks.items() if anchor_id in track.observations]
            if anchor:
                # The upstream reverse tracker must start with anchor state, without later
                # births or removals from a forward pass. Native IDs are then session-local.
                predictor.handle_request({"type": "reset_session", "session_id": session_id})
                reverse_start = add_prompt()
                forward_masks = {i: mask for i, mask in _masks(prompted["outputs"], size).items()
                                 if i in anchor_matches}
                reverse_masks = _masks(reverse_start["outputs"], size)
                matches = _match_anchor_masks(forward_masks, reverse_masks)
                save(propagate("backward"), {back: ("", front) for back, front in matches.items()}, "b")
            if len(seen) != len(frames_by_index):
                raise ValueError(f"SAM returned {len(seen)} of {len(frames_by_index)} frames for {concept!r}")
            if instance:
                for key, track in pass_tracks.items():
                    track.reference_eligible = not key[0] and anchor_matches == [track.native_id]
            elapsed = time.perf_counter() - start
            passes.append({
                "concept": concept, "elapsed_seconds": elapsed, "frames": len(seen),
                "fps": len(seen) / elapsed, "tracks_before_deduplication": len(pass_tracks),
                **({"discovery_frame_id": instance.frame_id, "discovery_tracking_index": anchor,
                    "discovery_timestamp_s": frames_by_index[anchor].timestamp_s,
                    "anchor_native_ids": anchor_matches, "matched_reverse_native_ids": matches if anchor else {}}
                   if instance else {}),
            })
            tracks.extend(pass_tracks[key] for key in sorted(pass_tracks))
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})

    retained = []
    duplicates = []
    # Prefer a grounded reference, then denser coverage.
    for track in sorted(tracks, key=lambda item: (item.reference_eligible is not True, -len(item.observations))):
        duplicate = next((
            other for other in retained
            if other.concept != track.concept
            and (
                track.observations.keys() <= other.observations.keys()
                or (other.reference_eligible is True and track.reference_eligible is not True)
            )
            and _same_instance(track, other)
        ), None)
        if duplicate is None:
            retained.append(track)
        else:
            duplicates.append({
                "suppressed_object_id": track.object_id, "suppressed_concept": track.concept,
                "kept_object_id": duplicate.object_id,
            })
            for observation in track.observations.values():
                observation.mask_path.unlink()
    return TrackingResult(sorted(retained, key=lambda track: track.object_id), duplicates, passes)


def _masks(output, size):
    if output is None:
        return {}
    ids = np.asarray(output["out_obj_ids"])
    masks = np.asarray(output["out_binary_masks"])
    if ids.ndim != 1 or len(ids) != len(masks) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Inconsistent SAM IDs and masks")
    result = {}
    for native_id, mask in zip(ids, masks, strict=True):
        if mask.shape != size or mask.dtype != np.bool_:
            raise ValueError("SAM mask must be boolean on the source grid")
        if mask.any():
            result[int(native_id)] = mask
    return result


def _match_anchor_masks(forward, backward):
    pairs = [(back, front) for back, candidate in backward.items() for front, target in forward.items()
             if np.count_nonzero(candidate & target) / np.count_nonzero(candidate | target) >= 0.9]
    return {back: front for back, front in pairs
            if sum(left == back for left, _ in pairs) == sum(right == front for _, right in pairs) == 1}


def _same_instance(left: SamTrack, right: SamTrack) -> bool:
    """Suppress only sustained cross-concept mask overlap on shared source frames."""
    common = sorted(left.observations.keys() & right.observations.keys())
    if len(common) < 2:
        return False
    sampled = np.linspace(0, len(common) - 1, min(8, len(common)), dtype=int)
    matches = 0
    for index in sampled:
        a = left.observations[common[index]]
        b = right.observations[common[index]]
        ax0, ay0, ax1, ay1 = a.box_xyxy
        bx0, by0, bx1, by1 = b.box_xyxy
        if max(ax0, bx0) >= min(ax1, bx1) or max(ay0, by0) >= min(ay1, by1):
            continue
        with Image.open(a.mask_path) as mask:
            a_mask = np.asarray(mask, dtype=bool)
        with Image.open(b.mask_path) as mask:
            b_mask = np.asarray(mask, dtype=bool)
        intersection = np.count_nonzero(a_mask & b_mask)
        union = np.count_nonzero(a_mask | b_mask)
        if intersection / union >= 0.70:
            matches += 1
    return matches >= 2 and matches / len(sampled) >= 0.75


def geometry_observations(
    tracks: list[SamTrack], frames: FrameSet, descriptions: dict[str, str],
) -> tuple[list[ObjectObservation], list[ObjectRecord]]:
    """Select observations at exact geometry frames and retain SAM identities."""
    keyframes = set(frames.keyframe_ids)
    observations, objects = [], []
    for track in tracks:
        description = descriptions.get(track.object_id)
        members = [
            replace(observation, phrase=description or track.concept)
            for frame_id, observation in sorted(track.observations.items())
            if frame_id in keyframes
        ]
        if members:
            observations.extend(members)
            objects.append(ObjectRecord(
                track.object_id, [o.observation_id for o in members], track.concept, description,
                track.prompt.text if track.prompt else None,
                track.prompt.frame_id if track.prompt else None, track.reference_eligible,
            ))
    observations.sort(key=lambda item: (item.frame_id, item.observation_id))
    return observations, objects


def write_tracking_metadata(output: Path, frames: FrameSet, result: TrackingResult) -> Path:
    """Persist masks, exact sample correspondence and run measurements."""
    def asset(path: Path) -> str:
        return path.relative_to(output).as_posix()

    frame_rows = [
        {"tracking_index": index, "frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
         "image_path": asset(frame.image_path)}
        for index, frame in enumerate(frames.frames)
    ]
    frame_by_id = {row["frame_id"]: row for row in frame_rows}
    payload = {
        "source_video": frames.video_path.name,
        "frames": frame_rows,
        "runtime": result.runtime,
        "concept_passes": result.passes,
        "duplicate_tracks": result.duplicates,
        "tracks": [
            {
                "object_id": track.object_id, "semantic_concept": track.concept,
                "native_track_id": track.native_id,
                **({"instance_prompt": track.prompt.text, "discovery_frame_id": track.prompt.frame_id,
                    "reference_eligible": track.reference_eligible} if track.prompt else {}),
                "observations": [
                    {**frame_by_id[frame_id], "observation_id": item.observation_id,
                     "mask_path": asset(item.mask_path), "box_xyxy": item.box_xyxy}
                    for frame_id, item in sorted(track.observations.items())
                ],
            }
            for track in result.tracks
        ],
    }
    path = output / "tracking.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return path
