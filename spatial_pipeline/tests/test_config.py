from pathlib import Path

import pytest
import yaml

from spatial_pipeline.config import load_config


def write_config(tmp_path, **overrides):
    values = {
        "pipeline": "object_rgb",
        "video_path": None,
        "keyframe_interval": 20,
        "output_dir": "../output",
        "depth": {"method": "moge_v2", "model_path": None, "device": "cpu"},
        "pose": {
            "method": "lingbot_map", "model_path": None, "device": "cpu",
            "image_size": 518, "num_scale_frames": 8,
        },
        "captioner": {
            "method": "qwen2_5_vl", "model_path": None, "device": "cpu",
            "prompt_name": "object_appearance_v1", "max_new_tokens": 1024,
        },
        "segmenter": {
            "detector_method": "grounding_dino", "mask_method": "sam",
            "detector_model_path": None, "mask_model_path": None, "device": "cpu",
            "box_threshold": 0.3, "text_threshold": 0.25,
        },
        "fuser": {"method": "shared_scale", "params": {"sample_stride": 8, "max_relative_error": 0.2}},
        "association": {"method": "centroid_dbscan", "params": {"eps": 1.5}},
    }
    values.update(overrides)
    config_path = tmp_path / "configs" / "object_rgb.yaml"
    config_path.parent.mkdir(exist_ok=True)
    config_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return config_path


def test_repository_template():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "object_rgb.yaml")

    assert config.video_path == root / "data" / "test1-youtube-short" / "sample_5min.mp4"
    assert config.pipeline == "object_rgb"
    assert config.keyframe_interval == 20
    assert config.output_dir == root / "data" / "output"
    assert config.depth.method == "moge_v2"
    assert config.depth.model_path is None
    assert config.depth.device == "cuda:0"
    assert config.fuser.method == "direct"
    assert config.fuser.params == {}
    assert config.captioner.prompt_name == "object_appearance_v1"


def test_captioner_rejects_inline_prompt(tmp_path):
    config_path = write_config(tmp_path, captioner={
        "method": "qwen2_5_vl", "model_path": None, "device": "cpu",
        "prompt": "Return a JSON string array.", "max_new_tokens": 1024,
    })

    with pytest.raises(ValueError, match="Unknown captioner fields: prompt"):
        load_config(config_path)


def test_unconfigured_video(tmp_path):
    config = load_config(write_config(tmp_path))

    assert config.video_path is None


def test_relative_paths_use_config_directory(tmp_path):
    config_path = write_config(tmp_path, video_path="../videos/clip.mp4")

    config = load_config(config_path)

    assert config.video_path == tmp_path / "videos" / "clip.mp4"
    assert config.output_dir == tmp_path / "output"
    assert not config.output_dir.exists()


def test_absolute_paths_are_preserved(tmp_path):
    video_path = tmp_path / "clip.mp4"
    output_dir = tmp_path / "output"
    config_path = write_config(
        tmp_path, video_path=str(video_path), output_dir=str(output_dir)
    )

    config = load_config(config_path)

    assert config.video_path == video_path
    assert config.output_dir == output_dir


@pytest.mark.parametrize("interval", [0, -1, 1.5, True, "20", None])
def test_invalid_keyframe_interval(tmp_path, interval):
    config_path = write_config(tmp_path, keyframe_interval=interval)

    with pytest.raises(ValueError, match="keyframe_interval"):
        load_config(config_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("video_path", ""),
        ("video_path", 123),
        ("output_dir", None),
        ("output_dir", " "),
        ("output_dir", False),
    ],
)
def test_invalid_path_fields(tmp_path, field, value):
    config_path = write_config(tmp_path, **{field: value})

    with pytest.raises(ValueError, match=field):
        load_config(config_path)


@pytest.mark.parametrize("field", ["pipeline", "video_path", "keyframe_interval", "output_dir", "depth"])
def test_missing_field(tmp_path, field):
    config_path = write_config(tmp_path)
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    del values[field]
    config_path.write_text(yaml.safe_dump(values), encoding="utf-8")

    with pytest.raises(ValueError, match=f"Missing configuration fields: {field}"):
        load_config(config_path)


def test_unknown_field(tmp_path):
    config_path = write_config(tmp_path, keyframe_intervel=10)

    with pytest.raises(ValueError, match="Unknown configuration fields: keyframe_intervel"):
        load_config(config_path)


def test_pipeline_is_selected_before_its_fields_are_parsed(tmp_path):
    path = tmp_path / "unknown.yaml"
    path.write_text("pipeline: unknown_workflow\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported pipeline"):
        load_config(path)


@pytest.mark.parametrize("content", ["", "[]", "20"])
def test_requires_yaml_mapping(tmp_path, content):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(config_path)


def test_depth_paths_use_config_directory(tmp_path):
    for model_path in ("../models/moge.pt", str(tmp_path / "models" / "moge.pt")):
        config_path = write_config(
            tmp_path,
            depth={"method": "moge_v2", "model_path": model_path, "device": "cpu"},
        )

        config = load_config(config_path)

        assert config.depth.model_path == tmp_path / "models" / "moge.pt"
        assert config.depth.device == "cpu"
        assert not config.depth.model_path.exists()


@pytest.mark.parametrize("depth", [None, [], "moge_v2"])
def test_depth_requires_mapping(tmp_path, depth):
    with pytest.raises(ValueError, match="depth must be a YAML mapping"):
        load_config(write_config(tmp_path, depth=depth))


@pytest.mark.parametrize("field", ["method", "model_path", "device"])
def test_missing_depth_field(tmp_path, field):
    depth = {"method": "moge_v2", "model_path": None, "device": "cpu"}
    del depth[field]

    with pytest.raises(ValueError, match=f"Missing depth fields: {field}"):
        load_config(write_config(tmp_path, depth=depth))


def test_unknown_depth_field(tmp_path):
    depth = {"method": "moge_v2", "model_path": None, "device": "cpu", "methd": "moge_v2"}

    with pytest.raises(ValueError, match="Unknown depth fields: methd"):
        load_config(write_config(tmp_path, depth=depth))


@pytest.mark.parametrize(
    "field,value",
    [("method", ""), ("method", None), ("device", " "), ("device", 0),
     ("model_path", ""), ("model_path", False)],
)
def test_invalid_depth_fields(tmp_path, field, value):
    depth = {"method": "moge_v2", "model_path": None, "device": "cpu"}
    depth[field] = value

    with pytest.raises(ValueError, match=f"depth.{field}"):
        load_config(write_config(tmp_path, depth=depth))


def test_da3_pose_allows_omitting_lingbot_scale_frame_count(tmp_path):
    config = load_config(write_config(
        tmp_path,
        pose={"method": "da3_nested", "model_path": None, "device": "cpu", "image_size": 504},
    ))

    assert config.pose.method == "da3_nested"
    assert config.pose.num_scale_frames is None


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "8"])
def test_pose_scale_frame_count_must_be_positive_integer_when_supplied(tmp_path, value):
    with pytest.raises(ValueError, match="pose.num_scale_frames"):
        load_config(write_config(
            tmp_path,
            pose={
                "method": "da3_nested", "model_path": None, "device": "cpu",
                "image_size": 504, "num_scale_frames": value,
            },
        ))
