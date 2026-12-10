import os
from pathlib import Path

import av
import numpy as np
from PIL import Image
import pytest

from spatial_pipeline.config import DepthConfig, load_config
from spatial_pipeline.contracts import Frame
from spatial_pipeline.modules.depth import _convert_moge_output, _save_frame_depth, estimate_depth


@pytest.mark.parametrize("height,width", [(4, 6), (9, 5)])
def test_pixel_intrinsics_preserve_camera_rays(height, width):
    normalized = np.array([[0.7, 0, 0.35], [0, 1.1, 0.65], [0, 0, 1]])
    _, pixel_intrinsics = _convert_moge_output(
        np.ones((height, width)), np.ones((height, width), dtype=bool), normalized,
    )
    pixels = np.array([[0, 0, 1], [width - 1, height - 1, 1], [1, 2, 1]], dtype=float)
    uv = pixels.copy()
    uv[:, 0] = (pixels[:, 0] + 0.5) / width
    uv[:, 1] = (pixels[:, 1] + 0.5) / height

    pixel_rays = np.linalg.solve(pixel_intrinsics, pixels.T)
    normalized_rays = np.linalg.solve(normalized, uv.T)

    np.testing.assert_allclose(pixel_rays, normalized_rays, atol=1e-12)


def test_moge_conversion_uses_nan_without_changing_input():
    depth = np.array([[1.5, 2.5, np.inf], [np.nan, -1.0, 0.0]], dtype=np.float64)
    mask = np.array([[True, False, True], [True, True, True]])

    converted, _ = _convert_moge_output(depth, mask, np.eye(3))

    assert converted.dtype == np.float32
    assert converted.shape == depth.shape
    assert converted[0, 0] == 1.5
    assert np.isnan(converted.ravel()[1:]).all()
    assert depth[0, 1] == 2.5


def test_save_preserves_frame_depth_and_pixel_intrinsics(tmp_path):
    depth = np.array([[1.5, np.nan, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    intrinsics = np.array([[400.0, 0, 1.2], [0, 410.0, 0.7], [0, 0, 1]])

    result = _save_frame_depth(40, depth, intrinsics, tmp_path)
    saved = np.load(result.depth_path, allow_pickle=False)

    assert result.frame_id == 40
    assert result.depth_path == tmp_path / "frame_000040.npy"
    assert saved.dtype == np.float32
    np.testing.assert_array_equal(saved, depth)
    np.testing.assert_array_equal(result.intrinsics, intrinsics)


def test_saved_frame_is_not_overwritten(tmp_path):
    depth = np.ones((2, 3), dtype=np.float32)
    result = _save_frame_depth(20, depth, np.eye(3), tmp_path)

    with pytest.raises(FileExistsError):
        _save_frame_depth(20, depth * 2, np.eye(3), tmp_path)

    np.testing.assert_array_equal(np.load(result.depth_path), depth)


def test_nonempty_output_is_preserved(tmp_path):
    existing = tmp_path / "keep.txt"
    existing.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="depth_dir must be empty"):
        estimate_depth(
            [Frame(0, 0.0, tmp_path / "rgb.png")], tmp_path,
            DepthConfig("moge_v2", tmp_path / "missing.pt", "cpu"),
        )

    assert existing.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("model_path", ["missing.pt", "."])
def test_configured_moge_requires_local_checkpoint_file(tmp_path, model_path):
    depth_dir = tmp_path / "depth"
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        "pipeline: object_rgb\n"
        "video_path: null\nkeyframe_interval: 20\noutput_dir: output\n"
        f"depth:\n  method: moge_v2\n  model_path: {model_path}\n  device: cpu\n"
        "pose:\n  method: lingbot_map\n  model_path: null\n  device: cpu\n"
        "  image_size: 518\n  num_scale_frames: 8\n"
        "captioner:\n  method: qwen2_5_vl\n  model_path: null\n  device: cpu\n"
        "  prompt_name: object_appearance_v1\n  max_new_tokens: 1024\n"
        "segmenter:\n  detector_method: grounding_dino\n  mask_method: sam\n"
        "  detector_model_path: null\n  mask_model_path: null\n  device: cpu\n"
        "  box_threshold: 0.3\n  text_threshold: 0.25\n"
        "fuser:\n  method: shared_scale\n  params:\n"
        "    sample_stride: 8\n    max_relative_error: 0.2\n"
        "association:\n  method: centroid_dbscan\n  params:\n    eps: 1.5\n",
        encoding="utf-8",
    )
    config = load_config(config_path)

    with pytest.raises(FileNotFoundError, match="Local MoGe-2 checkpoint") as error:
        estimate_depth(
            [Frame(0, 0.0, tmp_path / "rgb.png")], depth_dir, config.depth,
        )

    assert str(config.depth.model_path) in str(error.value)
    assert not depth_dir.exists()


def test_unconfigured_model_path(tmp_path):
    depth_dir = tmp_path / "depth"

    with pytest.raises(ValueError, match="depth.model_path"):
        estimate_depth(
            [Frame(0, 0.0, tmp_path / "rgb.png")], depth_dir,
            DepthConfig("moge_v2", None, "cpu"),
        )

    assert not depth_dir.exists()


@pytest.mark.parametrize("method", ["moge_v3", "da3_nested", "typo"])
@pytest.mark.parametrize("empty", [True, False])
def test_unsupported_method_fails_before_inference(tmp_path, method, empty):
    depth_dir = tmp_path / "depth"
    frames = [] if empty else [Frame(0, 0.0, tmp_path / "rgb.png")]

    with pytest.raises(ValueError, match="Unsupported depth method"):
        estimate_depth(frames, depth_dir, DepthConfig(method, None, "cpu"))

    assert not depth_dir.exists()


def test_empty_frames_need_no_model_or_output(tmp_path):
    depth_dir = tmp_path / "depth"

    assert estimate_depth([], depth_dir, DepthConfig("moge_v2", None, "cpu")) == []
    assert not depth_dir.exists()


@pytest.mark.skipif(
    not os.environ.get("SPATIAL_PIPELINE_TEST_DEPTH_CHECKPOINT"),
    reason="Set SPATIAL_PIPELINE_TEST_DEPTH_CHECKPOINT to enable real MoGe-2 inference",
)
def test_real_moge_depth(tmp_path):
    for name in ("SPATIAL_PIPELINE_TEST_VIDEO", "SPATIAL_PIPELINE_TEST_DEVICE"):
        assert os.environ.get(name), f"Set {name} for real inference"
    video_path = Path(os.environ["SPATIAL_PIPELINE_TEST_VIDEO"])
    checkpoint = Path(os.environ["SPATIAL_PIPELINE_TEST_DEPTH_CHECKPOINT"])
    device = os.environ["SPATIAL_PIPELINE_TEST_DEVICE"]
    frames = []
    with av.open(str(video_path)) as container:
        for frame_id, decoded in enumerate(container.decode(video=0)):
            if frame_id % 20 == 0:
                assert decoded.time is not None
                image_path = tmp_path / f"frame_{frame_id:06d}.png"
                decoded.to_image().save(image_path)
                frames.append(Frame(frame_id, decoded.time, image_path))
            if len(frames) == 3:
                break
    assert len(frames) == 3, "The real test video must contain at least 41 frames"

    depth_dir = tmp_path / "depth"
    results = estimate_depth(frames, depth_dir, DepthConfig("moge_v2", checkpoint, device))

    assert [result.frame_id for result in results] == [0, 20, 40]
    assert sorted(depth_dir.iterdir()) == [result.depth_path for result in results]
    for frame, result in zip(frames, results):
        with Image.open(frame.image_path) as image:
            width, height = image.size
        depth = np.load(result.depth_path, allow_pickle=False)
        intrinsics = np.array(result.intrinsics)
        valid = np.isfinite(depth)
        assert depth.shape == (height, width)
        assert depth.dtype == np.float32
        assert valid.any()
        assert (depth[valid] > 0).all()
        assert np.isnan(depth[~valid]).all()
        assert intrinsics.shape == (3, 3)
        assert np.isfinite(intrinsics).all()
        assert intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0
        np.testing.assert_allclose(intrinsics[:2, 2], [(width - 1) / 2, (height - 1) / 2])
        np.testing.assert_array_equal(intrinsics[2], [0, 0, 1])
