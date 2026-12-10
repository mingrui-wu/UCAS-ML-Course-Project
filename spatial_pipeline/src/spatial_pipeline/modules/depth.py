"""Configured depth estimation and persistence, before pose alignment."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_pipeline.config import DepthConfig
from spatial_pipeline.contracts import Frame, FrameDepth


def _save_frame_depth(
    frame_id: int,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    depth_dir: Path,
) -> FrameDepth:
    """Save already-normalized float32 depth and preserve its pixel intrinsics."""
    depth_path = depth_dir / f"frame_{frame_id:06d}.npy"
    with depth_path.open("xb") as stream:
        np.save(stream, depth, allow_pickle=False)
    return FrameDepth(
        frame_id,
        depth_path,
        tuple(tuple(float(value) for value in row) for row in intrinsics),
    )


def estimate_depth(
    frames: list[Frame],
    depth_dir: str | Path,
    config: DepthConfig,
) -> list[FrameDepth]:
    """Select an implementation and save results in input-frame order.

    Implementations receive the full frame list and yield (frame_id, depth, K):
    float32 z-depth in model-estimated metres, NaN for invalid pixels, and pixel
    intrinsics on the original RGB grid. They own model loading, preprocessing,
    inference scheduling and output conversion.
    depth_dir must be absent or empty. Errors propagate and partial files
    remain for inspection. With a supported method, an empty frame list produces
    no files or model load. Currently only moge_v2 is implemented.
    """
    if config.method == "moge_v2":
        infer = _infer_moge
    else:
        raise ValueError(f"Unsupported depth method: {config.method!r}; available: moge_v2")
    if not frames:
        return []
    depth_dir = Path(depth_dir).expanduser().resolve()
    if depth_dir.exists() and any(depth_dir.iterdir()):
        raise FileExistsError(f"depth_dir must be empty: {depth_dir}")

    results = []
    for frame_id, depth, intrinsics in infer(frames, config.model_path, config.device):
        if not results:
            depth_dir.mkdir(parents=True, exist_ok=True)
        results.append(_save_frame_depth(frame_id, depth, intrinsics, depth_dir))
    return results


def _convert_moge_output(
    depth: np.ndarray, mask: np.ndarray, intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert MoGe validity and normalized K to NaN depth and pixel K."""
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    depth = np.where(mask & np.isfinite(depth) & (depth > 0), depth, np.nan)
    pixel_transform = np.array([[width, 0, -0.5], [0, height, -0.5], [0, 0, 1]])
    return depth, pixel_transform @ intrinsics


def _infer_moge(
    frames: list[Frame], model_path: Path | None, device: str,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Load MoGe v2 once; infer saved RGB frames without extra resize or scaling."""
    if model_path is None:
        raise ValueError("Set depth.model_path to a local MoGe-2 checkpoint file")
    checkpoint = Path(model_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local MoGe-2 checkpoint not found: {checkpoint}")

    import torch
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(checkpoint).to(device).eval()
    for frame in frames:
        with Image.open(frame.image_path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        prediction = model.infer(image_tensor, use_fp16=model.device.type == "cuda")
        depth = prediction["depth"].cpu().numpy()
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"Depth does not match the RGB grid at frame {frame.frame_id}")
        depth, intrinsics = _convert_moge_output(
            depth,
            prediction["mask"].cpu().numpy(),
            prediction["intrinsics"].cpu().numpy(),
        )
        yield frame.frame_id, depth, intrinsics
