"""Configured clip-local grouping without deleting observations."""

from math import isfinite

from spatial_pipeline.config import AssociationConfig
from spatial_pipeline.contracts import ObjectObservation, ObjectRecord


def associate_objects(
    observations: list[ObjectObservation],
    config: AssociationConfig,
) -> list[ObjectRecord]:
    """Select an algorithm and assign IDs to its observation groups.

    Methods return one group label per observation. Input observation IDs must
    be unique within the clip. Records and members follow (frame_id,
    observation_id) order, so reordering the same input does not change IDs.
    IDs are local to this result, not stable across changed inputs or settings.
    No observations or asset files are changed. Only centroid_dbscan is supported.
    """
    if config.method == "centroid_dbscan":
        cluster = _cluster_centroids
    else:
        raise ValueError(
            f"Unsupported association method: {config.method!r}; "
            "available: centroid_dbscan"
        )

    if len({item.observation_id for item in observations}) != len(observations):
        raise ValueError("observation_id must be unique within the clip")
    ordered = sorted(observations, key=lambda item: (item.frame_id, item.observation_id))
    labels = cluster(ordered, config.params)
    groups: dict[int, list[str]] = {}
    for observation, label in zip(ordered, labels, strict=True):
        groups.setdefault(label, []).append(observation.observation_id)
    return [
        ObjectRecord(f"object_{index:06d}", members)
        for index, members in enumerate(groups.values(), start=1)
    ]


def _cluster_centroids(
    observations: list[ObjectObservation], params: dict[str, object],
) -> list[int]:
    """DBSCAN with min_samples=1: connected components of radius neighbours.

    eps uses the same world units as position_world. Missing positions
    remain singletons. As in the legacy baseline, phrases and frame IDs do not
    constrain merging; a chain of neighbours can join more distant endpoints.
    Query one neighbourhood at a time rather than storing an N x N matrix or
    all edges. Dense neighbourhoods can still require quadratic work.
    """
    if set(params) != {"eps"}:
        raise ValueError("centroid_dbscan params must contain exactly 'eps'")
    eps = params["eps"]
    if type(eps) not in (int, float) or not isfinite(eps) or eps <= 0:
        raise ValueError("association.params.eps must be a positive finite number")

    for item in observations:
        if item.position_world is not None and not all(map(isfinite, item.position_world)):
            raise ValueError(f"Non-finite position_world: {item.observation_id}")
    labels = list(range(len(observations)))
    valid = [i for i, item in enumerate(observations) if item.position_world is not None]
    if len(valid) < 2:
        return labels

    from scipy.spatial import cKDTree

    tree = cKDTree([observations[i].position_world for i in valid])
    visited = [False] * len(valid)
    for seed in range(len(valid)):
        if visited[seed]:
            continue
        visited[seed] = True
        pending = [seed]
        while pending:
            current = pending.pop()
            labels[valid[current]] = valid[seed]
            for neighbour in tree.query_ball_point(tree.data[current], r=eps):
                if not visited[neighbour]:
                    visited[neighbour] = True
                    pending.append(neighbour)
    return labels
