from pathlib import Path

import av
import numpy as np
from PIL import Image
import pytest
from scipy.spatial import cKDTree

from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.dataset import read_json, write_json
from spatial_pipeline.qa.generate import generate, reference
from spatial_pipeline.qa.geometry import (
    RejectedCandidate, camera_coordinates, ego_motion, motion_direction, relative_direction,
    surface_distance, surface_points,
)
from spatial_pipeline.qa.llamafactory import export
from spatial_pipeline.qa.source import Track


def test_distance_uses_closest_visible_pixels_and_ignores_invalid_depth():
    k_inv = np.linalg.inv([[2, 0, 1], [0, 4, 0], [0, 0, 1]])
    depth = np.array([[2, 2, 2, 2, 2, np.nan, -1]])
    config = QAConfig(min_valid_depth_pixels=2)
    a = surface_points(depth, np.array([[1, 1, 0, 0, 0, 1, 1]]), k_inv, config)
    b = surface_points(depth, np.array([[0, 0, 1, 1, 1, 0, 0]]), k_inv, config)
    distance, closest_a, closest_b = surface_distance(cKDTree(a), cKDTree(b))
    assert distance == pytest.approx(1)
    assert np.linalg.norm(a.mean(0) - b.mean(0)) == pytest.approx(2.5)
    np.testing.assert_allclose(closest_a, [0, 0, 2])
    np.testing.assert_allclose(closest_b, [1, 0, 2])
    with pytest.raises(RejectedCandidate, match="insufficient_valid_mask_depth"):
        surface_points(depth, np.array([[1, 0, 0, 0, 0, 1, 0]]), k_inv, config)


def test_surface_distance_checks_points_between_upper_bound_samples():
    a = np.tile([10.0, 0.0, 0.0], (1025, 1))
    a[1] = [0, 0, 0]
    b = np.tile([0.0, 0.0, 0.5], (1026, 1))
    distance, closest_a, closest_b = surface_distance(cKDTree(b), cKDTree(a))
    assert distance == pytest.approx(0.5)
    np.testing.assert_array_equal(closest_a, b[0])
    np.testing.assert_array_equal(closest_b, a[1])


@pytest.mark.parametrize(("x", "z", "answer"), [
    (1, 1, "front-right"), (-1, 1, "front-left"), (1, -1, "back-right"), (-1, -1, "back-left"),
])
def test_relative_direction_quadrants_in_camera_ground_plane(x, z, answer):
    configs = QAConfig()
    assert relative_direction([[0, 20, 0], [0, -10, 3], [x, -1, z]], configs)[0] == answer
    assert relative_direction([[0, 0, 0], [3, 0, 0], [z, 0, -x]], configs)[0] == answer


def test_relative_direction_rejects_clear_cardinal_and_degenerate_references():
    with pytest.raises(RejectedCandidate, match="ambiguous_quadrant"):
        relative_direction([[0, 0, 0], [0, 0, 2], [0, 0, 1]], QAConfig())
    with pytest.raises(RejectedCandidate, match="degenerate_reference"):
        relative_direction([[0, 0, 0], [0, 0, 2], [0.01, 2, 2]], QAConfig())


@pytest.mark.parametrize(("axis", "answer"), [
    ([1, 0, 0], "right"), ([-1, 0, 0], "left"), ([0, 0, 1], "forward"), ([0, 0, -1], "backward"),
])
def test_motion_direction_rotates_world_displacement_into_initial_camera(axis, answer):
    pose = np.array([[0, 0, 1, 20], [0, 1, 0, 10], [-1, 0, 0, 30], [0, 0, 0, 1]])
    camera_path = np.linspace(0, 3, 4)[:, None] * axis
    world_path = camera_path @ pose[:3, :3].T + pose[:3, 3]
    label, _, distance, coherence = motion_direction(camera_coordinates(world_path, pose), QAConfig())
    assert label == answer
    assert distance == pytest.approx(3)
    assert coherence == pytest.approx(1)


@pytest.mark.parametrize(("path", "reason"), [
    ([[0, 0, 0], [0, 1, 0]], "insufficient_object_displacement"),
    ([[0, 0, 0], [1, 0, 1]], "ambiguous_motion_direction"),
    ([[0, 0, 0], [10, 0, 0], [1, 0, 0]], "inconsistent_object_motion"),
])
def test_motion_rejects_weak_ambiguous_and_reversing_paths(path, reason):
    with pytest.raises(RejectedCandidate, match=reason):
        motion_direction(path, QAConfig())


@pytest.mark.parametrize(("path", "answer"), [
    ([[0, 0, 0], [0, 0, 8]], "straight"),
    ([[0, 0, 0], [0, 0, 4], [4, 0, 4]], "right turn"),
    ([[0, 0, 0], [0, 0, 4], [-4, 0, 4]], "left turn"),
    ([[0, 0, 0], [0, 0, 4], [3, 0, 4], [3, 0, 0]], "u-turn"),
])
def test_ego_motion_uses_travel_headings(path, answer):
    assert ego_motion(path, QAConfig())[0] == answer


def test_ego_motion_rejects_low_travel_and_multiple_turns():
    with pytest.raises(RejectedCandidate, match="insufficient_camera_travel"):
        ego_motion([[0, 0, 0], [0, 0, 0.1]], QAConfig())
    with pytest.raises(RejectedCandidate, match="inconsistent_camera_path"):
        ego_motion([[0, 0, 0], [0, 0, 6], [6, 0, 6], [6, 0, 12]], QAConfig())


def test_references_reject_duplicate_names_and_keep_distinct_appearances():
    person = Track("person1", "person", "person with a white shirt", [])
    duplicate = Track("person2", "person", "person with a white shirt", [])
    woman = Track("person3", "woman", "woman wearing a black coat", [])
    unknown = Track("person4", "person", "", [])
    with pytest.raises(RejectedCandidate):
        reference(person, [person, duplicate])
    with pytest.raises(RejectedCandidate):
        reference(unknown, [person, unknown])
    assert reference(person, [person, unknown]) == person.appearance
    assert reference(person, [person, woman]) == person.appearance
    assert reference(unknown, [unknown]) == "person"


def test_reference_prefers_discovery_and_rejects_multiple_tracks_for_that_prompt():
    a = Track("a", "person", "different caption", [], "person in a yellow jacket", True)
    b = Track("b", "person", "", [], "person in a yellow jacket", False)
    assert reference(a, [a]) == a.instance_prompt
    for track, visible in ((a, [a, b]), (b, [b])):
        with pytest.raises(RejectedCandidate, match="ambiguous_object_reference"):
            reference(track, visible)


def build_video(path: Path):
    # Match the perception decoder's presentation-order IDs with a nonzero PTS origin.
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.width = 32
        stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index in range(8):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            frame.pts = 60 + index
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    with av.open(str(path)) as container:
        return [frame.time for frame in container.decode(video=0)]


def build_metadata(root: Path, timestamps, *, sparse_track=False, mask_format="npy"):
    metadata = {
        "schema_version": 1, "pipeline": "object_rgb_sam31",
        "geometry": {
            "camera_axes": "right/down/forward", "depth": "z-depth",
            "units": "model-estimated metres; not calibrated against ground truth",
        },
        "frames": [], "observations": [], "objects": [],
    }
    np.save(root / "depth.npy", np.full((32, 32), 2, np.float32))
    for index, timestamp in enumerate(timestamps):
        pose = np.eye(4)
        pose[2, 3] = index
        metadata["frames"].append({
            "frame_id": index, "timestamp_s": timestamp, "depth_path": "depth.npy",
            "intrinsics": [[2, 0, 0], [0, 2, 0], [0, 0, 1]], "T_world_from_camera": pose.tolist(),
        })
    for i, category in enumerate(("person", "bench", "door")):
        mask = np.zeros((32, 32), dtype=bool)
        mask[:10, i * 10:i * 10 + 9] = True
        mask_path = f"mask_{i}.{mask_format}"
        if mask_format == "png":
            Image.fromarray(mask).save(root / mask_path)
        else:
            np.save(root / mask_path, mask)
        ids = []
        for index in range(len(timestamps)):
            if i == 0 and sparse_track and index % 2:
                continue
            observation_id = f"obs_{i}_{index}"
            ids.append(observation_id)
            position = ([index, 0, 0], [0, 0, 4], [2, 0, 2])[i]
            metadata["observations"].append({
                "observation_id": observation_id, "frame_id": index,
                "position_world": position, "mask_path": mask_path,
            })
        metadata["objects"].append({
            "object_id": f"sam31_{i}", "semantic_concept": category, "appearance_description": None,
            "observation_ids": ids,
        })
    path = root / "metadata.json"
    write_json(path, metadata)
    return path


@pytest.mark.parametrize("mask_format", ("npy", "png"))
def test_generation_and_selected_llamafactory_export(tmp_path, mask_format):
    video = tmp_path / "clip.mp4"
    timestamps = build_video(video)
    assert timestamps[0] == pytest.approx(60)
    metadata = build_metadata(tmp_path, timestamps, mask_format=mask_format)
    config = QAConfig(max_samples_per_task=dict.fromkeys(("T1", "T2", "T3", "T4"), 2), seed=12, numeric_precision=3)
    output = tmp_path / "canonical"
    counts = generate([(metadata, video)], output, config)
    repeated = tmp_path / "repeated"
    assert generate([(metadata, video)], repeated, config) == counts
    files = [output / "qa_pairs.json", repeated / "qa_pairs.json"]
    assert files[0].read_bytes() == files[1].read_bytes()
    records = read_json(files[0])
    assert {row["task"] for row in records} == {"T1", "T2", "T3", "T4"}
    for row in records:
        assert "sam31_" not in row["question"]
        assert max(row["metadata"]["timestamps_s"]) < 8
        assert (output / row["video_path"]).read_bytes() == video.read_bytes()
        if row["task"] == "T1":
            assert row["answer_type"] == "numeric"
            assert row["answer"] in {"2.000", "12.000"}
            assert f"{row['metadata']['timestamps_s'][0]:.2f} seconds" in row["question"]
        if row["task"] == "T3":
            assert row["answer"] == "right"
        if row["task"] == "T4":
            assert row["answer"] == "straight"
    ids = {records[0]["id"], records[-1]["id"]}
    destination = tmp_path / "llamafactory"
    report = export([files[0]], destination, "qa_test", ids)
    assert report["samples"] == 2
    assert report["unique_videos"] == 1
    assert report["task_distribution"] == {"T1": 1, "T4": 1}
    assert read_json(destination / "dataset_info.json")["qa_test"]["formatting"] == "sharegpt"
    for row in read_json(destination / "train.json"):
        assert [message["role"] for message in row["messages"]] == ["user", "assistant"]
        assert row["messages"][0]["content"].count("<video>") == 1
        assert (destination / row["videos"][0]).read_bytes() == video.read_bytes()
    with pytest.raises(ValueError, match="Unknown selected QA IDs"):
        export([files[0]], tmp_path / "unknown", "qa_test", {"absent"})


def test_generation_rejects_motion_gaps_and_mismatched_timestamps(tmp_path):
    video = tmp_path / "clip.mp4"
    timestamps = build_video(video)
    metadata = build_metadata(tmp_path, timestamps, sparse_track=True)
    config = QAConfig(enabled_tasks=("T3",))
    stats = generate([(metadata, video)], tmp_path / "sparse", config)
    assert stats["T3"]["valid"] == 0
    assert stats["T3"]["rejection_reasons"]["insufficient_temporal_coverage"] == 1
    path = build_metadata(tmp_path, [time - 60 for time in timestamps])
    with pytest.raises(ValueError, match="PTS does not match"):
        generate([(path, video)], tmp_path / "mismatch", config)
