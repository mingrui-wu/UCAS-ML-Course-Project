from fractions import Fraction
import shutil

import av
import numpy as np
import pytest
import yaml

from spatial_pipeline.config import load_config
from spatial_pipeline.course import _completed, run_course
from spatial_pipeline.modules.dataloader import sample_frames
from spatial_pipeline.modules.video import make_clip
from spatial_pipeline.pipeline import _select_instances
from spatial_pipeline.qa.dataset import file_sha256, read_json, write_json


def course_config(tmp_path, **overrides):
    path = tmp_path / "course.yaml"
    values = {
        "pipeline": "course", "input_dir": "videos", "output_dir": "output",
        "model_root": "models", "device": "cuda:1",
    }
    path.write_text(yaml.safe_dump(values | overrides))
    return load_config(path)


def test_course_defaults_and_advanced_settings(tmp_path):
    config = course_config(tmp_path, qa={"seed": 12}, sam31={"describe_tracks": True})
    assert config.input_dir == tmp_path / "videos"
    assert config.output_dir == tmp_path / "output"
    assert config.perception.depth.model_path == tmp_path / "models/moge-2-vitl/model.pt"
    assert config.perception.pose.device == "cuda:1"
    assert config.perception.sam31.describe_tracks
    assert config.perception.sam31.max_concepts == 8
    assert config.perception.captioner.prompt_name == "object_appearance_v1"
    assert (config.clip_duration_s, config.tracking_fps, config.geometry_fps, config.qa.seed) == (30, 5, 1, 12)
    with pytest.raises(ValueError, match="multiple"):
        course_config(tmp_path, tracking_fps=5, geometry_fps=2)
    with pytest.raises(ValueError, match="outside"):
        course_config(tmp_path, input_dir="output/clips")


def test_discovery_keeps_prompt_wording_and_covisible_instances():
    selected = _select_instances({
        0: ["person", "Red bicycle", "yellow bag"],
        20: ["Black Street Lamp", "red bicycle"],
        40: ["person in a yellow jacket", "tree"],
    }, limit=4)
    assert [(r.text, r.frame_id) for r in selected] == [
        ("Red bicycle", 0), ("yellow bag", 0),
        ("Black Street Lamp", 20), ("person in a yellow jacket", 40),
    ]


def test_time_grid_with_variable_pts_and_missing_ticks(tmp_path):
    video = tmp_path / "sample.mp4"
    with av.open(str(video), "w") as handle:
        stream = handle.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for pts in (50, 51, 57, 58, 64, 75, 76, 96, 104):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 25)
            handle.mux(stream.encode(frame))
        handle.mux(stream.encode(None))
    with av.open(str(video)) as handle:
        pts = [frame.time for frame in handle.decode(video=0)]
    geo, tracking = sample_frames(video, tmp_path, 5, 1)
    assert [f.frame_id for f in tracking.frames] == [0, 2, 4, 5, 7, 8]
    assert [f.frame_id for f in geo.frames] == [0, 5, 8]
    assert [f.timestamp_s for f in geo.frames] == [pts[i] for i in (0, 5, 8)]
    assert all(f.timestamp_s == pts[f.frame_id] for f in tracking.frames)


def test_adjacent_clips_preserve_variable_frame_timing(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to verify adjacent clips")
    source = tmp_path / "source.mp4"
    source_pts = (0, 3, 6, 12, 15, 21, 23)
    with av.open(str(source), "w") as handle:
        stream = handle.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index, pts in enumerate(source_pts):
            pixels = np.full((32, 32, 3), 32 * index, np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 25)
            handle.mux(stream.encode(frame))
        handle.mux(stream.encode(None))

    for number, (start, end) in enumerate(((0, 12), (12, 24))):
        clip = tmp_path / f"clip-{number}.mp4"
        make_clip(ffmpeg, source, clip, start / 25, (end - start) / 25,
                  copy=False, preserve_timing=True)
        with av.open(str(clip)) as handle:
            frames = list(handle.decode(video=0))
        indices = [i for i, pts in enumerate(source_pts) if start <= pts < end]
        assert [frame.pts * frame.time_base for frame in frames] == [
            Fraction(source_pts[i] - start, 25) for i in indices
        ]
        assert [round(frame.to_ndarray(format="rgb24").mean() / 32) for frame in frames] == indices


def test_empty_course_reports_failure_without_training_registration(tmp_path):
    config = course_config(tmp_path)
    config.input_dir.mkdir()
    status = run_course(config)
    assert status["status"] == "empty_dataset"
    dataset = config.output_dir / "dataset"
    assert read_json(dataset / "qa_pairs.json") == []
    assert read_json(dataset / "manifest.json")["status"] == "empty"
    assert not (dataset / "dataset_info.json").exists()


def test_completed_clip_requires_original_content_and_assets(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"test clip identity")
    depth = tmp_path / "depth.npy"
    np.save(depth, np.ones((2, 2)))
    metadata = tmp_path / "metadata.json"
    write_json(metadata, {"frames": [{"image_path": "image.png", "depth_path": "depth.npy"}]})
    write_json(tmp_path / "tracking.json", {"frames": [], "tracks": []})
    state = {"metadata_sha256": file_sha256(metadata), "video_sha256": file_sha256(video)}
    write_json(tmp_path / "completed.json", state)
    assert _completed(tmp_path) is None
    (tmp_path / "image.png").touch()
    assert _completed(tmp_path) == state
    video.write_bytes(b"changed video")
    assert _completed(tmp_path) is None


def test_reverse_direction_seeds_require_a_unique_mask_match():
    from spatial_pipeline.modules.sam31 import _match_anchor_masks

    left = np.zeros((6, 6), dtype=bool)
    left[:2, :2] = True
    right = np.zeros_like(left)
    right[-2:, -2:] = True
    assert _match_anchor_masks({4: left, 7: right}, {20: right, 30: left}) == {20: 7, 30: 4}
    assert _match_anchor_masks({4: left}, {20: right, 30: left, 31: left}) == {}
