"""Geometry for x-right, y-down, z-forward camera coordinates."""

import numpy as np
from scipy.spatial import cKDTree

from spatial_pipeline.qa.config import QAConfig


class RejectedCandidate(ValueError):
    """A candidate has insufficient evidence for an unambiguous label."""


def surface_points(depth, mask, inverse_intrinsics, config: QAConfig):
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("depth and mask must share a two-dimensional RGB grid")
    rows, cols = np.nonzero(mask)
    z = depth[rows, cols]
    valid = np.isfinite(z) & (z > 0)
    count = np.count_nonzero(valid)
    if count < config.min_valid_depth_pixels or count < len(z) * config.min_valid_depth_fraction:
        raise RejectedCandidate("insufficient_valid_mask_depth")
    pixels = np.column_stack((cols[valid], rows[valid], np.ones(count)))
    return (pixels @ inverse_intrinsics.T) * z[valid, None]


def surface_distance(a: cKDTree, b: cKDTree):
    """Exact closest pair, with the evidence points in argument order."""
    if a.n > b.n:
        distance, point_b, point_a = surface_distance(b, a)
        return distance, point_a, point_b
    step = (a.n + 1023) // 1024
    distances, neighbors = b.query(a.data[::step], k=1)
    index = int(np.argmin(distances))
    best = float(distances[index]), a.data[index * step], b.data[neighbors[index]]
    if step == 1 or best[0] == 0:
        return best
    # A real point pair supplies an upper bound; the second pass still checks every point.
    distances, neighbors = b.query(a.data, k=1, distance_upper_bound=best[0])
    index = int(np.argmin(distances))
    if distances[index] < best[0]:
        return float(distances[index]), a.data[index], b.data[neighbors[index]]
    return best


def camera_coordinates(world, c2w):
    return (np.asarray(world) - c2w[:3, 3]) @ c2w[:3, :3]


def signed_angle(forward, target):
    """Return a horizontal angle in degrees, positive for a right turn."""
    x, z = forward
    tx, tz = target
    return float(np.degrees(np.arctan2(z * tx - x * tz, x * tx + z * tz)))


def relative_direction(positions, config: QAConfig):
    a, b, c = np.asarray(positions)[:, [0, 2]]
    forward, target = b - a, c - a
    if min(np.linalg.norm(forward), np.linalg.norm(target), np.linalg.norm(c - b)) < config.min_reference_separation_m:
        raise RejectedCandidate("degenerate_reference")
    angle = signed_angle(forward, target)
    if abs((angle + 45) % 90 - 45) <= config.relative_margin_deg:
        raise RejectedCandidate("ambiguous_quadrant")
    label = ("front" if abs(angle) < 90 else "back") + ("-right" if angle > 0 else "-left")
    return label, angle


def motion_direction(camera_positions, config: QAConfig):
    path = np.asarray(camera_positions)[:, [0, 2]]
    displacement = path[-1] - path[0]
    distance = float(np.linalg.norm(displacement))
    if distance < config.min_motion_displacement_m:
        raise RejectedCandidate("insufficient_object_displacement")
    traveled = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    coherence = float(distance / traveled)
    if coherence < config.min_motion_coherence:
        raise RejectedCandidate("inconsistent_object_motion")
    angle = signed_angle((0, 1), displacement)
    if abs((angle + 90) % 90 - 45) <= config.motion_margin_deg:
        raise RejectedCandidate("ambiguous_motion_direction")
    label = ("forward", "right", "backward", "left")[int(np.floor((angle + 45) / 90)) % 4]
    return label, angle, distance, coherence


def ego_motion(camera_positions, config: QAConfig):
    """Classify travel using endpoint headings and the intervening path."""
    path = np.asarray(camera_positions)[:, [0, 2]]
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.r_[0.0, lengths.cumsum()]
    path_length = float(cumulative[-1])
    if path_length < config.min_camera_path_m:
        raise RejectedCandidate("insufficient_camera_travel")
    moving = np.r_[True, lengths > 0]
    marks = np.linspace(0, path_length, 7)
    samples = np.column_stack([
        np.interp(marks, cumulative[moving], axis[moving]) for axis in path.T
    ])
    headings = np.diff(samples, axis=0)
    if min(np.linalg.norm(headings[[0, -1]], axis=1)) < config.min_camera_heading_m:
        raise RejectedCandidate("insufficient_camera_heading_travel")
    if np.any(np.linalg.norm(headings, axis=1) < path_length / 18):
        raise RejectedCandidate("inconsistent_camera_path")
    turns = [signed_angle(a, b) for a, b in zip(headings, headings[1:])]
    angle = signed_angle(headings[0], headings[-1])
    if sum(map(abs, turns)) - abs(angle) > config.camera_max_heading_excess_deg:
        raise RejectedCandidate("inconsistent_camera_path")
    heading_change = abs(angle)
    if heading_change <= config.camera_straight_max_deg:
        label = "straight"
    elif config.camera_turn_min_deg <= heading_change <= config.camera_turn_max_deg:
        label = "right turn" if angle > 0 else "left turn"
    elif heading_change >= config.camera_uturn_min_deg:
        label = "u-turn"
    else:
        raise RejectedCandidate("ambiguous_camera_turn")
    return label, angle, path_length
