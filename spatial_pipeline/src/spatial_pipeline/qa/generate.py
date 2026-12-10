"""Generate canonical spatial QA using existing object_rgb_sam31 outputs."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb, perm
from pathlib import Path
from random import Random

import numpy as np
from scipy.spatial import cKDTree

from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.dataset import copy_video, new_dataset, validate_record, write_json
from spatial_pipeline.qa.geometry import (
    RejectedCandidate, camera_coordinates, ego_motion, motion_direction,
    relative_direction, surface_distance, surface_points,
)
from spatial_pipeline.qa.source import Track, load_clip, load_mask
from spatial_pipeline.qa.templates import QUESTIONS


MIN_SHARED_MASK_PIXELS = 32


def eligible_references(visible: list[Track]) -> dict[str, str]:
    """Prefer anchored instance text and reject duplicate names in the queried context."""
    names = {t.object_id: t.instance_prompt or t.appearance or t.category for t in visible}
    mentions = Counter(label for t in visible for label in {names[t.object_id], t.category} if label)
    return {
        t.object_id: names[t.object_id] for t in visible
        if t.reference_eligible is not False and mentions[names[t.object_id]] == 1
    }


def reference(track: Track, visible: list[Track]) -> str:
    name = eligible_references(visible).get(track.object_id)
    if name is None:
        raise RejectedCandidate("ambiguous_object_reference")
    return name


class Samples:
    def __init__(self, config):
        self.config = config
        self.records = {task: [] for task in config.enabled_tasks}
        self.valid = Counter()
        self.rejections = {task: Counter() for task in config.enabled_tasks}
        self.unavailable = {task: Counter() for task in config.enabled_tasks}
        self.random = {task: Random(f"{config.seed}/{task}") for task in config.enabled_tasks}

    def accept(self, task, clip, answer, frame_ids, object_ids, evidence, **template_values):
        identity = [clip.video_digest, clip.metadata_digest, task, frame_ids, object_ids]
        qa_id = sha256(json.dumps(identity).encode()).hexdigest()
        record = {
            "id": f"{task.lower()}-{qa_id}",
            "video_path": f"videos/{clip.video_digest}{clip.video.suffix.lower()}",
            "task": task,
            "question": QUESTIONS[task].format(**template_values),
            "answer": answer,
            "answer_type": "numeric" if task == "T1" else "categorical",
            "metadata": {
                "frame_ids": frame_ids,
                "timestamps_s": [clip.frames[frame_id].timestamp for frame_id in frame_ids],
                "object_ids": object_ids,
                **evidence,
            },
        }
        validate_record(record)
        self.valid[task] += 1
        pool, limit = self.records[task], self.config.max_samples_per_task[task]
        if len(pool) < limit:
            pool.append(record)
        elif limit:
            index = self.random[task].randrange(self.valid[task])
            if index < limit:
                pool[index] = record


def static_questions(clip, samples):
    config = samples.config
    tasks = tuple(task for task in config.enabled_tasks if task in ("T1", "T2"))
    need_trees = "T1" in tasks
    need_positions = "T2" in tasks
    reliable = set()
    for frame_id, frame in clip.frames.items():
        items = clip.visible.get(frame_id, [])
        tracks = [track for track, _ in items]
        if not tracks:
            for task in tasks:
                samples.unavailable[task]["too_few_visible_tracks"] += 1
            continue
        depth = np.load(frame.depth, mmap_mode="r", allow_pickle=False)
        names = eligible_references(tracks) if tasks else {}
        trees, positions, masks = {}, {}, {}
        for track, observation in items:
            object_id = track.object_id
            if object_id not in names and "T3" not in samples.records:
                continue
            mask = load_mask(observation.mask)
            try:
                points = surface_points(depth, mask, frame.inverse_intrinsics, config)
            except RejectedCandidate:
                continue
            if need_trees and object_id in names:
                trees[object_id] = cKDTree(points)
            if observation.world is not None:
                reliable.add((frame_id, object_id))
                if need_positions and object_id in names:
                    positions[object_id] = camera_coordinates(observation.world, frame.c2w)
            if object_id in trees or object_id in positions:
                masks[object_id] = mask

        # Shared pixels lift to the same 3D points even when the masks' IoU is small.
        overlapping = {
            frozenset((a, b)) for a, b in combinations(masks, 2)
            if np.count_nonzero(masks[a] & masks[b]) >= MIN_SHARED_MASK_PIXELS
        }
        for task in tasks:
            required = 2 if task == "T1" else 3
            if len(tracks) < required:
                samples.unavailable[task]["too_few_visible_tracks"] += 1
                continue
            count = comb if task == "T1" else perm
            samples.rejections[task]["ambiguous_object_reference"] += count(len(tracks), required) - count(len(names), required)
            support = trees if task == "T1" else positions
            samples.rejections[task]["insufficient_valid_geometry"] += count(len(names), required) - count(len(support), required)
            # T2 is ordered: the same three objects can define distinct viewpoints.
            candidates = combinations(support, required) if task == "T1" else permutations(support, required)
            for objects in candidates:
                if overlapping and any(frozenset(pair) in overlapping for pair in combinations(objects, 2)):
                    samples.rejections[task]["overlapping_instance_masks"] += 1
                    continue
                values = dict(zip(("a", "b", "c"), (names[key] for key in objects)))
                if task == "T1":
                    a, b = (trees[key] for key in objects)
                    distance, point_a, point_b = surface_distance(a, b)
                    answer = f"{distance:.{config.numeric_precision}f}"
                    evidence = {
                        "value": distance, "unit": "m", "surface_point_counts": [a.n, b.n],
                        "closest_points_camera_m": [point_a.tolist(), point_b.tolist()],
                    }
                else:
                    try:
                        points = [positions[key] for key in objects]
                        answer, angle = relative_direction(points, config)
                    except RejectedCandidate as error:
                        samples.rejections[task][str(error)] += 1
                        continue
                    evidence = {"angle_deg": angle, "object_positions_camera_m": [point.tolist() for point in points]}
                samples.accept(task, clip, answer, [frame_id], list(objects), evidence, time=frame.timestamp, **values)
    return reliable


def motion_questions(clip, samples, reliable):
    config = samples.config
    rejections = samples.rejections["T3"]
    for track in clip.tracks:
        items = [item for item in track.observations if (item.frame_id, track.object_id) in reliable]
        if len(items) < config.min_motion_observations:
            rejections["insufficient_track_observations"] += 1
            continue
        times = np.array([clip.frames[item.frame_id].timestamp for item in items])
        if times[-1] - times[0] < config.min_motion_duration_s:
            rejections["insufficient_motion_duration"] += 1
            continue
        intervals = 0
        for i, start in enumerate(times):
            stop = np.searchsorted(times, start + config.max_motion_duration_s, side="right")
            for j in range(i + config.min_motion_observations - 1, stop):
                end = times[j]
                if end - start < config.min_motion_duration_s:
                    continue
                intervals += 1
                if np.diff(times[i:j + 1]).max() > config.max_observation_gap_s:
                    rejections["insufficient_temporal_coverage"] += 1
                    continue
                interval = items[i:j + 1]
                frame_ids = [item.frame_id for item in interval]
                first, last = frame_ids[0], frame_ids[-1]
                try:
                    positions = camera_coordinates([item.world for item in interval], clip.frames[first].c2w)
                    answer, angle, distance, coherence = motion_direction(positions, config)
                    competitors = {
                        other.object_id: other
                        for frame_id, visible in clip.visible.items() if first <= frame_id <= last
                        for other, _ in visible
                    }
                    name = reference(track, list(competitors.values()))
                except RejectedCandidate as error:
                    rejections[str(error)] += 1
                    continue
                samples.accept(
                    "T3", clip, answer, frame_ids, [track.object_id], {
                        "angle_deg": angle, "horizontal_displacement_m": distance, "path_coherence": coherence,
                        "displacement_camera_m": (positions[-1] - positions[0]).tolist(),
                        "object_positions_world_m": [item.world.tolist() for item in interval],
                    }, a=name, start=start, end=end,
                )
        if not intervals:
            rejections["no_interval_within_duration_limits"] += 1


def camera_question(clip, samples):
    config = samples.config
    frames = list(clip.frames.values())
    try:
        if len(frames) < config.min_camera_observations:
            raise RejectedCandidate("insufficient_camera_observations")
        if np.diff([0.0, *(frame.timestamp for frame in frames), clip.duration]).max() > config.max_observation_gap_s:
            raise RejectedCandidate("insufficient_temporal_coverage")
        world = np.array([frame.c2w[:3, 3] for frame in frames])
        answer, angle, length = ego_motion(camera_coordinates(world, frames[0].c2w), config)
    except RejectedCandidate as error:
        samples.rejections["T4"][str(error)] += 1
        return
    samples.accept("T4", clip, answer, list(clip.frames), [], {
        "angle_deg": angle, "horizontal_path_length_m": length, "camera_positions_world_m": world.tolist(),
    })


def generate(sources, output: Path, config: QAConfig):
    samples = Samples(config)
    manifests, videos = [], {}
    for metadata, video in sources:
        clip = load_clip(metadata, video)
        if clip.video_digest in videos:
            raise ValueError(f"Supply one perception output per distinct input video: {video}")
        videos[clip.video_digest] = video
        manifests.append({
            "video_file": video.name,
            "video_sha256": clip.video_digest,
            "metadata_file": metadata.name,
            "metadata_sha256": clip.metadata_digest,
            "source_pts_origin_s": clip.pts_origin,
            "duration_s": clip.duration,
            "geometry_frames": len(clip.frames),
            "tracks": len(clip.tracks),
            "usable_object_references": len({object_id for items in clip.visible.values()
                                              for object_id in eligible_references([t for t, _ in items])}),
        })
        if any(task in samples.records for task in ("T1", "T2", "T3")):
            reliable = static_questions(clip, samples)
            if "T3" in samples.records:
                motion_questions(clip, samples, reliable)
        if "T4" in samples.records:
            camera_question(clip, samples)

    records = [record for task in samples.records for record in sorted(samples.records[task], key=lambda row: row["id"])]
    counts = {
        task: {
            "valid": samples.valid[task], "selected": len(samples.records[task]),
            "rejected": sum(samples.rejections[task].values()), "rejection_reasons": dict(+samples.rejections[task]),
            "unavailable_contexts": dict(samples.unavailable[task]),
        } for task in samples.records
    }
    chosen = {Path(record["video_path"]).stem for record in records}
    with new_dataset(output) as staging:
        for digest in sorted(chosen):
            copy_video(videos[digest], staging, digest)
        write_json(staging / "qa_pairs.json", records)
        write_json(staging / "manifest.json", {
            "schema_version": 1, "config": asdict(config), "tasks": counts,
            "samples": len(records), "unique_videos": len(chosen), "sources": manifests,
        })
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs=2, action="append", required=True, metavar=("METADATA", "VIDEO"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    counts = generate(args.source, args.output, QAConfig.load(args.config))
    for task, stats in counts.items():
        print(f"{task}  valid={stats['valid']} rejected={stats['rejected']} selected={stats['selected']}")


if __name__ == "__main__":
    main()
