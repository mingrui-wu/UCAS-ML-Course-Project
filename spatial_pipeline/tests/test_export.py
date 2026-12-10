from dataclasses import replace
import json
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from spatial_pipeline.config import load_config
from spatial_pipeline.contracts import (
    Frame,
    FrameGeometry,
    FrameSet,
    ObjectObservation,
    ObjectRecord,
)
from spatial_pipeline.export import export_object_metadata


ROOT = Path(__file__).parents[1]


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), color=(1, 2, 3)).save(path)
    return path


def _npy(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return path


def _inputs(tmp_path: Path, *, observations=None, objects=None):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    image = _png(output_dir / "frames" / "frame_000000.png")
    depth = _npy(output_dir / "depth" / "frame_000000.npy", np.ones((2, 2), dtype=np.float32))
    mask = _npy(output_dir / "masks" / "obs_0.npy", np.ones((2, 2), dtype=bool))
    frame = Frame(0, 1.25, image)
    frames = FrameSet(tmp_path / "source.mp4", [frame], [0])
    geometry = FrameGeometry(
        0,
        depth,
        ((2.0, 0.0, 1.0), (0.0, 2.0, 1.0), (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
         (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )
    default_observations = [
        ObjectObservation("obs_0", 0, "red bag", (1.0, 2.0, 3.0, 4.0), mask, None),
    ]
    default_objects = [ObjectRecord("object_000001", ["obs_0"])]
    config = replace(load_config(ROOT / "configs" / "object_rgb.yaml"), output_dir=output_dir)
    return (
        config,
        frames,
        [geometry],
        {0: ["red bag", "door"]},
        default_observations if observations is None else observations,
        default_objects if objects is None else objects,
    )


def test_export_uses_relative_assets_and_keeps_none_and_unmatched_phrase(tmp_path):
    result = export_object_metadata(*_inputs(tmp_path))

    assert result == tmp_path / "run" / "metadata.json"
    metadata = json.loads(result.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["pipeline"] == "object_rgb"
    assert metadata["geometry"] == {
        "camera_axes": "right/down/forward",
        "depth": "z-depth",
        "pose": "T_world_from_camera (camera-to-world, C2W)",
        "units": "model-estimated metres; not calibrated against ground truth",
        "position_world": "visible surface centroid",
        "fuser_method": "direct",
    }
    assert metadata["frames"][0]["image_path"] == "frames/frame_000000.png"
    assert metadata["frames"][0]["depth_path"] == "depth/frame_000000.npy"
    assert metadata["frames"][0]["phrases"] == ["red bag", "door"]
    assert metadata["observations"][0]["mask_path"] == "masks/obs_0.npy"
    assert metadata["observations"][0]["position_world"] is None
    assert metadata["objects"] == [{"object_id": "object_000001", "observation_ids": ["obs_0"]}]


def test_export_allows_empty_target_result(tmp_path):
    config, frames, geometries, phrases, _, _ = _inputs(tmp_path, observations=[], objects=[])

    result = export_object_metadata(config, frames, geometries, phrases, [], [])

    metadata = json.loads(result.read_text(encoding="utf-8"))
    assert metadata["observations"] == []
    assert metadata["objects"] == []


def test_export_rejects_assets_outside_output_dir_without_creating_metadata(tmp_path):
    inputs = list(_inputs(tmp_path))
    external_mask = _npy(tmp_path / "external-mask.npy", np.ones((2, 2), dtype=bool))
    inputs[4] = [
        ObjectObservation("obs_0", 0, "red bag", (1.0, 2.0, 3.0, 4.0), external_mask),
    ]

    with pytest.raises(ValueError, match="outside output_dir"):
        export_object_metadata(*inputs)

    assert not (tmp_path / "run" / "metadata.json").exists()


def test_export_rejects_nan_without_creating_metadata(tmp_path):
    inputs = list(_inputs(tmp_path))
    observation = inputs[4][0]
    inputs[4] = [replace(observation, position_world=(float("nan"), 1.0, 2.0))]

    with pytest.raises(ValueError, match="Out of range float values"):
        export_object_metadata(*inputs)

    assert not (tmp_path / "run" / "metadata.json").exists()


def test_export_rejects_duplicate_object_membership_without_creating_metadata(tmp_path):
    inputs = list(_inputs(tmp_path))
    inputs[5] = [
        ObjectRecord("object_000001", ["obs_0"]),
        ObjectRecord("object_000002", ["obs_0"]),
    ]

    with pytest.raises(ValueError, match="exactly one object"):
        export_object_metadata(*inputs)

    assert not (tmp_path / "run" / "metadata.json").exists()


def test_cli_records_failed_input_and_preserves_that_output_directory(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        (ROOT / "configs" / "object_rgb.yaml").read_text(encoding="utf-8")
        .replace("../data/test1-youtube-short/sample_5min.mp4", "missing.mp4")
        .replace("../data/output", "output"),
        encoding="utf-8",
    )
    environment = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, str(ROOT / "run_pipeline.py"), "--config", str(config_path)]

    first = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True)

    output_dir = tmp_path / "output"
    record_path = output_dir / "run.json"
    assert first.returncode != 0
    assert not (output_dir / "metadata.json").exists()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error"]["type"] == "FileNotFoundError"
    assert "Stage extract_keyframes started" in (output_dir / "run.log").read_text(encoding="utf-8")

    original_record = record_path.read_bytes()
    second = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True)

    assert second.returncode != 0
    assert "output_dir must be empty" in second.stderr
    assert record_path.read_bytes() == original_record


def test_run_package_versions_follow_environment_precedence(monkeypatch):
    from types import SimpleNamespace

    from run_pipeline import _package_versions, metadata

    distributions = [
        SimpleNamespace(metadata={"Name": "NumPy"}, version="1.26.4"),
        SimpleNamespace(metadata={"Name": "transformers"}, version="4.57.6"),
        SimpleNamespace(metadata={"Name": "numpy"}, version="2.2.6"),
        SimpleNamespace(metadata={"Name": "transformers"}, version="4.54.1"),
    ]
    monkeypatch.setattr(metadata, "distributions", lambda: iter(distributions))
    assert _package_versions() == {"NumPy": "1.26.4", "transformers": "4.57.6"}
