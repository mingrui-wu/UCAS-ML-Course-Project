"""Read geometry and SAM 3.1 track IDs from a completed perception run."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image

from spatial_pipeline.qa.dataset import file_sha256, portable_path, read_json


@dataclass
class Frame:
    frame_id: int
    timestamp: float
    depth: Path
    inverse_intrinsics: np.ndarray
    c2w: np.ndarray


@dataclass
class Observation:
    frame_id: int
    mask: Path
    world: np.ndarray | None


@dataclass
class Track:
    object_id: str
    category: str
    appearance: str
    observations: list[Observation]
    instance_prompt: str = ""
    reference_eligible: bool | None = None


@dataclass
class Clip:
    video: Path
    video_digest: str
    metadata: Path
    metadata_digest: str
    duration: float
    pts_origin: float
    frames: dict[int, Frame]
    tracks: list[Track]
    visible: dict[int, list[tuple[Track, Observation]]]


def load_mask(path: Path) -> np.ndarray:
    """Read the binary PNG or NumPy mask formats used by the geometry fuser."""
    if path.suffix == ".png":
        with Image.open(path) as image:
            mask = np.asarray(image)
    else:
        mask = np.load(path, mmap_mode="r", allow_pickle=False)
    if mask.dtype != np.bool_:
        raise ValueError(f"Expected a boolean instance mask: {path}")
    return mask


def phrase(text) -> str:
    if not isinstance(text, str):
        return ""
    text = " ".join(text.split()).rstrip(".")
    text = re.sub(r"^(?:an?|the)\s+", "", text, flags=re.IGNORECASE)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,.'’/()-]*", text):
        return ""
    if re.search(r"\b(?:id|track)\s*[#:_-]?\s*\d+\b|\bsam31\b", text, re.IGNORECASE):
        return ""
    return text.casefold()


def read_timing(video: Path, frame_pts: dict[int, float]):
    """Verify the geometry timestamps against the same RGB clip being exported."""
    remaining = set(frame_pts)
    origin = previous = None
    end = 0.0
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video}")
        stream = container.streams.video[0]
        for frame_id, decoded in enumerate(container.decode(stream)):
            timestamp = decoded.time
            if timestamp is None or not isfinite(timestamp) or (previous is not None and timestamp < previous):
                raise ValueError(f"Invalid decoded PTS at frame {frame_id} in {video}")
            if origin is None:
                origin = timestamp
            previous = timestamp
            end = timestamp + (decoded.duration or 0) * float(decoded.time_base)
            if frame_id in remaining:
                if abs(timestamp - frame_pts[frame_id]) > 1e-5:
                    raise ValueError(f"Video PTS does not match metadata at frame {frame_id}: {video}")
                remaining.remove(frame_id)
    if origin is None or remaining or end <= origin:
        raise ValueError(f"Video does not cover the metadata frame IDs: {video}")
    return origin, end - origin


def load_clip(metadata: Path, video: Path) -> Clip:
    data = read_json(metadata)
    if data.get("schema_version") != 1 or data.get("pipeline") != "object_rgb_sam31":
        raise ValueError(f"Expected schema 1 object_rgb_sam31 metadata: {metadata}")
    geometry = data["geometry"]
    if (
        geometry["camera_axes"] != "right/down/forward"
        or geometry["depth"] != "z-depth"
        or not geometry["units"].startswith("model-estimated metres")
    ):
        raise ValueError(f"Expected metric z-depth and right/down/forward camera axes: {metadata}")

    rows = sorted(data["frames"], key=lambda item: item["frame_id"])
    frame_pts = {row["frame_id"]: row["timestamp_s"] for row in rows}
    if not rows or len(frame_pts) != len(rows) or any(not isfinite(t) for t in frame_pts.values()):
        raise ValueError(f"Missing, duplicate, or invalid geometry frames: {metadata}")
    origin, duration = read_timing(video, frame_pts)
    frames = {}
    for row in rows:
        frame_id = row["frame_id"]
        k = np.asarray(row["intrinsics"], dtype=float)
        pose = np.asarray(row["T_world_from_camera"], dtype=float)
        if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(pose).all():
            raise ValueError(f"Invalid camera geometry at frame {frame_id}: {metadata}")
        frames[frame_id] = Frame(
            frame_id, float(frame_pts[frame_id] - origin),
            metadata.parent / portable_path(row["depth_path"]), np.linalg.inv(k), pose,
        )

    observations = {}
    for row in data["observations"]:
        frame_id = row["frame_id"]
        observation_id = row["observation_id"]
        if observation_id in observations or frame_id not in frames:
            raise ValueError(f"Duplicate observation or unknown frame: {observation_id}")
        world = row["position_world"]
        if world is not None:
            world = np.asarray(world, dtype=float)
            if world.shape != (3,) or not np.isfinite(world).all():
                raise ValueError(f"Invalid world position for {observation_id}")
        observations[observation_id] = Observation(
            frame_id, metadata.parent / portable_path(row["mask_path"]), world,
        )

    visible = defaultdict(list)
    tracks = []
    for row in sorted(data["objects"], key=lambda item: item["object_id"]):
        items = sorted((observations.pop(key) for key in row["observation_ids"]), key=lambda item: item.frame_id)
        if len({item.frame_id for item in items}) != len(items):
            raise ValueError(f"Multiple observations for {row['object_id']} in one frame")
        track = Track(
            row["object_id"], phrase(row.get("semantic_concept")), phrase(row.get("appearance_description")),
            items, phrase(row.get("instance_prompt")), row.get("reference_eligible"),
        )
        for item in items:
            visible[item.frame_id].append((track, item))
        tracks.append(track)
    if observations or len({track.object_id for track in tracks}) != len(tracks):
        raise ValueError("Every observation must belong to one uniquely identified track")
    return Clip(video, file_sha256(video), metadata, file_sha256(metadata), duration, origin, frames, tracks, visible)
