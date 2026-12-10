"""Configured depth/pose composition and visible-surface object positions."""

from dataclasses import replace
import logging
from math import isfinite
import warnings

import numpy as np
from PIL import Image

from spatial_pipeline.config import FuserConfig
from spatial_pipeline.contracts import FrameDepth, FrameGeometry, FramePose, ObjectObservation


def align_geometry(
    depths: list[FrameDepth], poses: list[FramePose], config: FuserConfig,
) -> list[FrameGeometry]:
    """Compose depth/K and C2W using the explicitly selected method.

    direct preserves both model outputs without fitting or checking their
    agreement. The caller chooses compatible units (currently MoGe metres and
    DA3 Nested estimated metres); this does not establish calibrated geometry.
    shared_scale fits a positive translation scale on alternating frames and
    requires all frames to pass its relative 3D RMSE check.
    """
    if config.method == "direct":
        return _compose_direct(depths, poses, config.params)
    if config.method == "shared_scale":
        return _align_shared_scale(depths, poses, config.params)
    raise ValueError(f"Unsupported fuser method: {config.method!r}; available: direct, shared_scale")


def _compose_direct(
    depths: list[FrameDepth], poses: list[FramePose], params: dict[str, object],
) -> list[FrameGeometry]:
    if params:
        raise ValueError("direct params must be empty")
    depth_ids = {item.frame_id for item in depths}
    pose_by_frame = {item.frame_id: item for item in poses}
    if len(depth_ids) != len(depths) or len(pose_by_frame) != len(poses):
        raise ValueError("Depth and pose frame IDs must each be unique")
    if depth_ids != pose_by_frame.keys():
        raise ValueError("Depth and pose must cover the same frame IDs")
    return [
        FrameGeometry(
            depth.frame_id, depth.depth_path, depth.intrinsics,
            pose_by_frame[depth.frame_id].T_world_from_camera,
        )
        for depth in depths
    ]


def _align_shared_scale(
    depths: list[FrameDepth], poses: list[FramePose], params: dict[str, object],
) -> list[FrameGeometry]:
    if set(params) != {"sample_stride", "max_relative_error"}:
        raise ValueError("shared_scale params must contain 'sample_stride' and 'max_relative_error'")
    stride, tolerance = params["sample_stride"], params["max_relative_error"]
    if type(stride) is not int or stride <= 0:
        raise ValueError("fuser.params.sample_stride must be a positive integer")
    if type(tolerance) not in (int, float) or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("fuser.params.max_relative_error must be a positive finite number")

    depth_by_frame = {item.frame_id: item for item in depths}
    pose_by_frame = {item.frame_id: item for item in poses}
    if len(depth_by_frame) != len(depths) or len(pose_by_frame) != len(poses):
        raise ValueError("Depth and pose frame IDs must each be unique")
    if depth_by_frame.keys() != pose_by_frame.keys():
        raise ValueError("Depth and pose must cover the same frame IDs")
    if not depths:
        return []
    frame_ids = sorted(depth_by_frame)
    if len(frame_ids) < 2:
        raise ValueError("shared_scale needs at least two frames for fitting and holdout checking")

    # Each frame has equal weight; divide points by metric distance so far-away
    # pixels do not dominate. The scalar least-squares solution is sum(a.b)/sum(a.a).
    numerator = denominator = 0.0
    for frame_id in frame_ids[::2]:
        metric, reference = _paired_points(depth_by_frame[frame_id], pose_by_frame[frame_id], stride)
        norm = np.linalg.norm(metric, axis=1, keepdims=True)
        metric, reference = metric / norm, reference / norm
        numerator += float(np.mean(np.sum(reference * metric, axis=1)))
        denominator += float(np.mean(np.sum(reference * reference, axis=1)))
    if not isfinite(denominator) or denominator <= 0:
        raise ValueError("Reference geometry cannot constrain a positive scale")
    scale = numerator / denominator
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Depth and pose do not admit a finite positive shared scale")

    worst_error = 0.0
    for index, frame_id in enumerate(frame_ids):
        metric, reference = _paired_points(depth_by_frame[frame_id], pose_by_frame[frame_id], stride)
        relative_squared = np.sum((scale * reference - metric) ** 2, axis=1) / np.sum(metric ** 2, axis=1)
        error = float(np.sqrt(np.mean(relative_squared)))
        if not isfinite(error) or error > tolerance:
            split = "holdout" if index % 2 else "fit"
            raise ValueError(
                f"Shared scale rejected at {split} frame {frame_id}: "
                f"relative 3D RMSE={error:.6g}, limit={tolerance:.6g}"
            )
        worst_error = max(worst_error, error)

    results = []
    for depth in depths:
        transform = np.asarray(pose_by_frame[depth.frame_id].T_world_from_camera, dtype=np.float64).copy()
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f"Invalid camera-to-world matrix at frame {depth.frame_id}")
        transform[:3, 3] *= scale
        results.append(FrameGeometry(
            depth.frame_id, depth.depth_path, depth.intrinsics,
            tuple(tuple(float(value) for value in row) for row in transform),
        ))
    logging.getLogger(__name__).info(
        "Shared scale=%g; frames=%d; holdout_frames=%d; max_relative_3d_rmse=%g",
        scale, len(frame_ids), len(frame_ids[1::2]), worst_error,
    )
    return results


def _paired_points(
    depth: FrameDepth, pose: FramePose, stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one frame pair and backproject matching original-grid pixels."""
    metric = np.load(depth.depth_path, mmap_mode="r", allow_pickle=False)
    reference = np.load(pose.reference_depth_path, mmap_mode="r", allow_pickle=False)
    if metric.ndim != 2 or metric.shape != reference.shape:
        raise ValueError(f"Depth grids do not match at frame {depth.frame_id}")
    sampled_metric, sampled_reference = metric[::stride, ::stride], reference[::stride, ::stride]
    valid = (
        np.isfinite(sampled_metric) & (sampled_metric > 0)
        & np.isfinite(sampled_reference) & (sampled_reference > 0)
    )
    rows, columns = np.nonzero(valid)
    if not len(rows):
        raise ValueError(f"No shared valid depth samples at frame {depth.frame_id}")
    rows, columns = rows * stride, columns * stride
    metric_points = _camera_points(metric, depth.intrinsics, rows, columns)
    reference_points = _camera_points(reference, pose.reference_intrinsics, rows, columns)
    if not np.isfinite(metric_points).all() or not np.isfinite(reference_points).all():
        raise ValueError(f"Non-finite backprojection at frame {depth.frame_id}")
    return metric_points, reference_points


def _camera_points(depth: np.ndarray, intrinsics, rows, columns) -> np.ndarray:
    pixels = np.column_stack((columns, rows, np.ones(len(rows))))
    rays = pixels @ np.linalg.inv(np.asarray(intrinsics, dtype=np.float64)).T
    return rays * (depth[rows, columns] / rays[:, 2])[:, None]


def locate_objects(
    observations: list[ObjectObservation], geometries: list[FrameGeometry],
) -> list[ObjectObservation]:
    """Return observation copies with world-space visible-surface centroids.

    Each frame's depth is opened once. Masks must be boolean arrays on its RGB
    grid. Empty valid surfaces retain position_world=None and report a warning.
    No denoising, motion assumption, point-cloud merging or identity inference is
    performed here; associate_objects consumes the returned observations.
    """
    geometry_by_frame = {item.frame_id: item for item in geometries}
    if len(geometry_by_frame) != len(geometries):
        raise ValueError("Geometry frame IDs must be unique")
    by_frame: dict[int, list[tuple[int, ObjectObservation]]] = {}
    for index, item in enumerate(observations):
        by_frame.setdefault(item.frame_id, []).append((index, item))
    results = list(observations)
    for frame_id, members in by_frame.items():
        if frame_id not in geometry_by_frame:
            raise ValueError(f"Missing geometry for observation frame {frame_id}")
        geometry = geometry_by_frame[frame_id]
        depth = np.load(geometry.depth_path, mmap_mode="r", allow_pickle=False)
        transform = np.asarray(geometry.T_world_from_camera, dtype=np.float64)
        if depth.ndim != 2 or transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f"Invalid aligned geometry at frame {frame_id}")
        valid_depth = np.isfinite(depth) & (depth > 0)
        for index, observation in members:
            if observation.mask_path.suffix == ".png":
                with Image.open(observation.mask_path) as image:
                    mask = np.asarray(image)
            else:
                mask = np.load(observation.mask_path, mmap_mode="r", allow_pickle=False)
            if mask.dtype != np.bool_ or mask.shape != depth.shape:
                raise ValueError(f"Mask must be boolean on the depth grid: {observation.observation_id}")
            rows, columns = np.nonzero(mask & valid_depth)
            position = None
            if len(rows):
                camera = _camera_points(depth, geometry.intrinsics, rows, columns).mean(axis=0)
                world = transform[:3, :3] @ camera + transform[:3, 3]
                if not np.isfinite(world).all():
                    raise ValueError(f"Non-finite world position: {observation.observation_id}")
                position = tuple(float(value) for value in world)
            else:
                warnings.warn(
                    f"No valid depth within mask: {observation.observation_id}", stacklevel=2,
                )
            results[index] = replace(observation, position_world=position)
    return results
