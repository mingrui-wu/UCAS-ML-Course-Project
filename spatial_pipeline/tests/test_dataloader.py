import os
from pathlib import Path

import av
from PIL import Image, ImageChops
import pytest

from spatial_pipeline.modules.dataloader import extract_keyframes


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_invalid_interval(tmp_path, interval):
    with pytest.raises(ValueError, match="keyframe_interval"):
        extract_keyframes(tmp_path / "missing.mp4", tmp_path / "frames", interval)


def test_existing_output_is_preserved(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    existing = frames_dir / "keep.txt"
    existing.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="frames_dir must be empty"):
        extract_keyframes(tmp_path / "missing.mp4", frames_dir, 20)

    assert existing.read_text(encoding="utf-8") == "keep"


def test_missing_video(tmp_path):
    frames_dir = tmp_path / "frames"

    with pytest.raises(FileNotFoundError):
        extract_keyframes(tmp_path / "missing.mp4", frames_dir, 20)

    assert not frames_dir.exists()


@pytest.mark.skipif(
    not os.environ.get("SPATIAL_PIPELINE_TEST_VIDEO"),
    reason="Set SPATIAL_PIPELINE_TEST_VIDEO to a real MP4 clip for integration testing",
)
def test_real_video_keyframes(tmp_path):
    video_path = Path(os.environ["SPATIAL_PIPELINE_TEST_VIDEO"]).resolve()
    interval = 20
    reference_times = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        frame_count = stream.frames
        assert frame_count > 0, "The test clip must have MP4 frame-count metadata"
        for frame_id, decoded in enumerate(container.decode(video=0)):
            if frame_id == 0:
                first_image = decoded.to_image()
            if frame_id % interval == 0:
                reference_times[frame_id] = float(decoded.pts * decoded.time_base)
            if frame_id == interval * 2:
                break

    frames_dir = tmp_path / "frames"
    result = extract_keyframes(video_path, frames_dir, interval)
    expected_ids = list(range(0, frame_count, interval))

    assert result.video_path == video_path
    assert result.keyframe_ids == expected_ids
    assert [frame.frame_id for frame in result.frames] == expected_ids
    assert sorted(frames_dir.iterdir()) == [frame.image_path for frame in result.frames]
    timestamps = [frame.timestamp_s for frame in result.frames]
    assert all(a < b for a, b in zip(timestamps, timestamps[1:]))
    for frame in result.frames:
        assert frame.image_path == frames_dir / f"frame_{frame.frame_id:06d}.png"
        if frame.frame_id in reference_times:
            assert frame.timestamp_s == pytest.approx(reference_times[frame.frame_id])
        with Image.open(frame.image_path) as saved:
            assert saved.format == "PNG"
            assert saved.mode == "RGB"
            assert saved.size == first_image.size
            saved.verify()
    with Image.open(result.frames[0].image_path) as saved:
        assert ImageChops.difference(saved, first_image).getbbox() is None
    print(f"Validated {len(result.frames)} keyframes in {frames_dir}")
