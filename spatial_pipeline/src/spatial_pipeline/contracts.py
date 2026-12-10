"""Data exchanged by the planned RGB annotation pipeline.

Frame IDs refer to frames in the input video/clip, never model sampling indices.
Geometry uses z-depth and right/down/forward camera axes. Depth and intrinsics
refer to the corresponding RGB image grid. FrameGeometry combines depth/K and
C2W for projection. Its scale handling is selected by fuser: direct assumes
model-estimated metre units without cross-model calibration; shared_scale
fits and checks a scale. T_world_from_camera maps camera to world.
These conventions are enforced by the adapters and geometry functions,
not by a generic validation layer in these data classes.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Frame:
    frame_id: int
    timestamp_s: float
    image_path: Path


@dataclass
class FrameSet:
    """Frames with saved RGB images, not necessarily every frame of the video.

    keyframe_ids refers to Frame.frame_id, not indices into frames. The current
    loader saves only keyframes, so both lists describe the same set of frames.
    """

    video_path: Path
    frames: list[Frame]
    keyframe_ids: list[int]


@dataclass
class FrameDepth:
    """Camera z-depth before pose/scale alignment, in model-estimated metres.

    depth_path stores a float32 NPY on the original RGB grid, with NaN for
    invalid pixels. Intrinsics use the same grid and integer pixel centres;
    their values remain floating point, including the principal point.
    """

    frame_id: int
    depth_path: Path
    intrinsics: tuple[tuple[float, ...], ...]  # 3 x 3, pixel units


@dataclass
class FramePose:
    """C2W and reference z-depth in one reconstruction's shared native scale.

    Reference depth is float32 NPY on the original RGB grid, with NaN where
    invalid or cropped away. Reference intrinsics use that grid's integer pixel
    centres. Native pose translation and reference depth share a scale, but
    have not been aligned to the independent depth estimator. DA3 Nested's
    native scale is model-estimated metres; LingBot's is anchor-normalized.
    """

    frame_id: int
    T_world_from_camera: tuple[tuple[float, ...], ...]  # 4 x 4
    reference_depth_path: Path
    reference_intrinsics: tuple[tuple[float, ...], ...]  # 3 x 3, pixel units


@dataclass
class FrameGeometry:
    """Projection inputs; direct composition does not verify depth/pose agreement."""

    frame_id: int
    depth_path: Path
    intrinsics: tuple[tuple[float, ...], ...]  # 3 x 3, pixel units
    T_world_from_camera: tuple[tuple[float, ...], ...]  # 4 x 4


@dataclass
class ObjectObservation:
    """Position is the visible surface centroid; None means no valid world 3D."""

    observation_id: str
    frame_id: int
    phrase: str
    box_xyxy: tuple[float, float, float, float]  # RGB pixel coordinates
    mask_path: Path
    position_world: tuple[float, float, float] | None = None


@dataclass
class ObjectRecord:
    """A clip-local identity; appearance phrases remain with its observations."""

    object_id: str
    observation_ids: list[str]
    semantic_concept: str | None = None
    appearance_description: str | None = None
    instance_prompt: str | None = None
    discovery_frame_id: int | None = None
    reference_eligible: bool | None = None
