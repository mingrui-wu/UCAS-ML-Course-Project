"""Configured sequence poses and reference geometry on the saved RGB grid."""

from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_pipeline.config import PoseConfig
from spatial_pipeline.contracts import Frame, FramePose


_PATCH_SIZE = 14


def estimate_pose(
    frames: list[Frame],
    pose_dir: str | Path,
    config: PoseConfig,
) -> list[FramePose]:
    """Estimate one shared-scale C2W pose per saved RGB frame.

    DA3 Nested and LingBot-Map run independently of the depth estimator. Each
    returns reference z-depth/K in its pose scale for optional shared-scale
    checking; direct composition does not consume this reference geometry.
    Object projection still uses the selected depth estimator.
    `pose_dir` must be absent or empty. Model-estimated scale is not ground truth.
    """
    if config.method == "da3_nested":
        infer = _infer_da3_nested
    elif config.method == "lingbot_map":
        infer = _infer_lingbot
    else:
        raise ValueError(
            f"Unsupported pose method: {config.method!r}; available: da3_nested, lingbot_map"
        )
    if not frames:
        return []
    if len({frame.frame_id for frame in frames}) != len(frames):
        raise ValueError("Frame IDs must be unique for pose estimation")
    if any(
        later.frame_id <= earlier.frame_id or later.timestamp_s <= earlier.timestamp_s
        for earlier, later in zip(frames, frames[1:])
    ):
        raise ValueError("Frames must be in strictly increasing video frame and timestamp order")
    pose_dir = Path(pose_dir).expanduser().resolve()
    if pose_dir.exists() and any(pose_dir.iterdir()):
        raise FileExistsError(f"pose_dir must be empty: {pose_dir}")

    results: list[FramePose] = []
    for frame_id, reference_depth, intrinsics, transform in infer(frames, config):
        if not results:
            pose_dir.mkdir(parents=True, exist_ok=True)
        reference_depth_path = pose_dir / f"frame_{frame_id:06d}_reference_depth.npy"
        with reference_depth_path.open("xb") as stream:
            np.save(stream, reference_depth, allow_pickle=False)
        results.append(
            FramePose(
                frame_id=frame_id,
                T_world_from_camera=_matrix_tuple(transform),
                reference_depth_path=reference_depth_path,
                reference_intrinsics=_matrix_tuple(intrinsics),
            )
        )
    return results


def _infer_da3_nested(
    frames: list[Frame], config: PoseConfig,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Run the pinned Nested model once using the validated ray-pose settings."""
    if config.model_path is None:
        raise ValueError("Set pose.model_path to a local DA3 Nested model directory")
    checkpoint = Path(config.model_path).expanduser().resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"DA3 Nested model directory not found: {checkpoint}")
    metadata = json.loads((checkpoint / "config.json").read_text())
    if not metadata["model_name"].startswith("da3nested-"):
        raise ValueError("da3_nested requires a DA3 Nested checkpoint")
    if config.image_size <= 0 or config.image_size % _PATCH_SIZE:
        raise ValueError("pose.image_size must be a positive multiple of 14")
    source_shapes = [_rgb_shape(frame) for frame in frames]
    if len(set(source_shapes)) != 1:
        raise ValueError("da3_nested requires all saved RGB frames to share a size")

    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(str(checkpoint), strict=True).to(config.device).eval()
    prediction = model.inference(
        [str(frame.image_path) for frame in frames], process_res=config.image_size,
        process_res_method="upper_bound_resize", ref_view_strategy="middle", use_ray_pose=True,
    )
    if prediction.extrinsics.shape != (len(frames), 3, 4):
        raise ValueError(f"Unexpected DA3 pose shape: {prediction.extrinsics.shape}")
    if prediction.intrinsics.shape != (len(frames), 3, 3):
        raise ValueError(f"Unexpected DA3 intrinsics shape: {prediction.intrinsics.shape}")
    if prediction.depth.ndim != 3 or prediction.depth.shape[0] != len(frames):
        raise ValueError(f"Unexpected DA3 depth shape: {prediction.depth.shape}")
    for index, frame in enumerate(frames):
        depth, intrinsics, c2w = _convert_da3_output(
            prediction.depth[index], prediction.intrinsics[index],
            prediction.extrinsics[index], source_shapes[index],
        )
        yield frame.frame_id, depth, intrinsics, c2w


def _convert_da3_output(
    depth: np.ndarray, intrinsics: np.ndarray, w2c: np.ndarray,
    source_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undo DA3's no-crop resize and convert its OpenCV W2C to C2W."""
    from scipy.ndimage import map_coordinates

    depth = np.asarray(depth, dtype=np.float32)
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    source_height, source_width = source_shape
    scale_y, scale_x = depth.shape[0] / source_height, depth.shape[1] / source_width
    # DA3 scales K rows directly; do not apply LingBot/MoGe half-pixel offsets.
    intrinsics = np.asarray(intrinsics, dtype=np.float64).copy()
    intrinsics[0, :] /= scale_x
    intrinsics[1, :] /= scale_y
    y, x = np.meshgrid(np.arange(source_height) * scale_y,
                       np.arange(source_width) * scale_x, indexing="ij")
    reference_depth = map_coordinates(
        depth, [y, x], order=1, mode="constant", cval=np.nan, prefilter=False,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3] = w2c
    if not np.isfinite(transform).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Non-finite DA3 pose or intrinsics")
    # get_extrinsic_from_camray returns C2W; the model inverts it to W2C.
    # The pinned model's comment reverses those names; API/export agree on W2C.
    return reference_depth, intrinsics, np.linalg.inv(transform)


def _infer_lingbot(
    frames: list[Frame], config: PoseConfig,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Load the pinned LingBot model once; checkpoint keys must match exactly."""
    if type(config.num_scale_frames) is not int or config.num_scale_frames <= 0:
        raise ValueError("LingBot-Map requires positive pose.num_scale_frames")
    if len(frames) < config.num_scale_frames:
        raise ValueError(
            "LingBot-Map requires at least pose.num_scale_frames input frames "
            f"(got {len(frames)}, need {config.num_scale_frames})"
        )
    if config.model_path is None:
        raise ValueError("Set pose.model_path to a local LingBot-Map checkpoint file")
    checkpoint = Path(config.model_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LingBot-Map checkpoint not found: {checkpoint}")
    if config.image_size <= 0 or config.image_size % _PATCH_SIZE:
        raise ValueError("pose.image_size must be a positive multiple of 14")

    source_shapes = [_rgb_shape(frame) for frame in frames]
    if len(set(source_shapes)) != 1:
        raise ValueError("lingbot_map currently requires all saved RGB frames to share a size")
    source_height, source_width = source_shapes[0]

    import torch
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.load_fn import load_and_preprocess_images
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    images = load_and_preprocess_images(
        [str(frame.image_path) for frame in frames],
        mode="crop",
        image_size=config.image_size,
        patch_size=_PATCH_SIZE,
    )
    model_height, model_width = (int(images.shape[-2]), int(images.shape[-1]))
    expected_height, expected_width, scale_x, scale_y, crop_top = _crop_transform(
        source_height, source_width, config.image_size,
    )
    if (model_height, model_width) != (expected_height, expected_width):
        raise ValueError(
            "LingBot-Map preprocessing shape differs from its documented crop transform: "
            f"got {(model_height, model_width)}, expected {(expected_height, expected_width)}"
        )

    device = torch.device(config.device)
    model = GCTStream(
        img_size=config.image_size,
        patch_size=_PATCH_SIZE,
        enable_3d_rope=True,
        max_frame_num=1024,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=config.num_scale_frames,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=True,  # PyTorch SDPA; the pinned package marks FlashInfer optional.
        camera_num_iterations=4,
    )
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint_data.get("model", checkpoint_data), strict=True)
    model = model.to(device).eval()

    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        model.aggregator = model.aggregator.to(dtype=dtype)
    else:
        dtype = torch.float32
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
        predictions = model.inference_streaming(
            images.to(device),
            num_scale_frames=config.num_scale_frames,
            keyframe_interval=1,
            output_device=torch.device("cpu"),
        )

    pose_encoding = predictions["pose_enc"]
    reference_depths = predictions.get("depth")
    if reference_depths is None:
        raise ValueError("LingBot-Map prediction did not include depth")
    poses, intrinsics = pose_encoding_to_extri_intri(
        pose_encoding, (model_height, model_width),
    )
    poses = poses.detach().float().cpu().numpy()
    intrinsics = intrinsics.detach().float().cpu().numpy()
    reference_depths = reference_depths.detach().float().cpu().numpy()
    if poses.shape != (1, len(frames), 3, 4):
        raise ValueError(f"Unexpected LingBot-Map pose shape: {poses.shape}")
    if intrinsics.shape != (1, len(frames), 3, 3):
        raise ValueError(f"Unexpected LingBot-Map intrinsics shape: {intrinsics.shape}")
    if reference_depths.shape != (1, len(frames), model_height, model_width, 1):
        raise ValueError(f"Unexpected LingBot-Map depth shape: {reference_depths.shape}")

    for index, frame in enumerate(frames):
        depth = _depth_on_source_grid(
            reference_depths[0, index, ..., 0],
            source_height,
            source_width,
            scale_x,
            scale_y,
            crop_top,
        )
        intrinsics_source = _intrinsics_on_source_grid(
            intrinsics[0, index], scale_x, scale_y, crop_top,
        )
        # The pinned demo and gct_stream_window projection use this as C2W;
        # pose_enc's inherited W2C docstring disagrees with that actual usage.
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :] = poses[0, index]
        yield frame.frame_id, depth, intrinsics_source, transform


def _rgb_shape(frame: Frame) -> tuple[int, int]:
    with Image.open(frame.image_path) as image:
        width, height = image.size
    return height, width


def _crop_transform(
    source_height: int,
    source_width: int,
    image_size: int,
) -> tuple[int, int, float, float, int]:
    """Match LingBot's `load_and_preprocess_images(..., mode='crop')`."""
    scale_x = image_size / source_width
    resized_height = round(source_height * scale_x / _PATCH_SIZE) * _PATCH_SIZE
    crop_top = (resized_height - image_size) // 2 if resized_height > image_size else 0
    return min(resized_height, image_size), image_size, scale_x, resized_height / source_height, crop_top


def _intrinsics_on_source_grid(
    intrinsics: np.ndarray,
    scale_x: float,
    scale_y: float,
    crop_top: int,
) -> np.ndarray:
    """Undo resize/crop using integer pixel-centre coordinates."""
    intrinsics = np.asarray(intrinsics, dtype=np.float32).copy()
    intrinsics[0, 0] /= scale_x
    intrinsics[1, 1] /= scale_y
    intrinsics[0, 2] = (intrinsics[0, 2] + 0.5) / scale_x - 0.5
    intrinsics[1, 2] = (intrinsics[1, 2] + crop_top + 0.5) / scale_y - 0.5
    return intrinsics


def _depth_on_source_grid(
    cropped_depth: np.ndarray,
    source_height: int,
    source_width: int,
    scale_x: float,
    scale_y: float,
    crop_top: int,
) -> np.ndarray:
    """Bilinearly resample only crop-covered source pixels; all others are NaN."""
    from scipy.ndimage import map_coordinates

    cropped_depth = np.asarray(cropped_depth, dtype=np.float32)
    cropped_depth = np.where(
        np.isfinite(cropped_depth) & (cropped_depth > 0), cropped_depth, np.nan,
    )
    x = (np.arange(source_width, dtype=np.float32) + 0.5) * scale_x - 0.5
    y = (np.arange(source_height, dtype=np.float32) + 0.5) * scale_y - 0.5 - crop_top
    return map_coordinates(
        cropped_depth, np.meshgrid(y, x, indexing="ij"),
        order=1, mode="constant", cval=np.nan, prefilter=False,
    )


def _matrix_tuple(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(value) for value in row) for row in matrix)
