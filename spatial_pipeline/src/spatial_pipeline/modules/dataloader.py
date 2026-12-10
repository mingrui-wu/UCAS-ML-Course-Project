"""Sequential RGB decoding and fixed-frame-interval keyframe extraction."""

from pathlib import Path

import av

from spatial_pipeline.contracts import Frame, FrameSet


def extract_keyframes(
    video_path: str | Path,
    frames_dir: str | Path,
    keyframe_interval: int,
) -> FrameSet:
    """Save frames 0, N, 2N, ... from the first video stream as RGB PNGs.

    Frame IDs use presentation order within the input video. Timestamps are
    decoded PTS times in seconds, without rebasing or deriving them from FPS.
    frames_dir must be absent or empty. Decode/write errors propagate; any
    images already written remain available for inspection after a failure.
    """
    return _extract_frames(video_path, frames_dir, keyframe_interval, tracking=False)


def extract_tracking_frames(
    video_path: str | Path, frames_dir: str | Path, frame_interval: int,
) -> FrameSet:
    """Save numerically ordered JPEGs for the predictor while retaining source PTS."""
    return _extract_frames(video_path, frames_dir, frame_interval, tracking=True)


def sample_frames(video_path: Path, output: Path, tracking_fps: int, geometry_fps: int):
    """Decode once, saving the first available frame on or after each time-grid tick."""
    if (type(tracking_fps) is not int or type(geometry_fps) is not int
        or geometry_fps <= 0 or tracking_fps <= 0 or tracking_fps % geometry_fps):
        raise ValueError("tracking_fps must be a positive integer multiple of geometry_fps")
    tracked, geometry = [], []
    tracking_dir, geometry_dir = output / "tracking_frames", output / "frames"
    tracking_dir.mkdir()
    geometry_dir.mkdir()
    origin = previous = None
    next_tracking = next_geometry = 0
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream: {video_path}")
        for frame_id, decoded in enumerate(container.decode(video=0)):
            if decoded.pts is None or decoded.time_base is None:
                raise ValueError(f"Missing presentation timestamp at frame {frame_id}")
            timestamp = decoded.pts * decoded.time_base
            if previous is not None and timestamp < previous:
                raise ValueError(f"Non-monotonic presentation timestamps in {video_path}")
            previous = timestamp
            if origin is None:
                origin = timestamp
            relative = timestamp - origin
            tick = int(relative * tracking_fps)
            if tick < next_tracking:
                continue
            next_tracking = tick + 1
            image = decoded.to_image()
            path = tracking_dir / f"{len(tracked):06d}.jpg"
            image.save(path, quality=95, subsampling=0)
            tracked.append(Frame(frame_id, float(timestamp), path))
            tick = int(relative * geometry_fps)
            if tick >= next_geometry:
                next_geometry = tick + 1
                path = geometry_dir / f"frame_{frame_id:06d}.png"
                image.save(path)
                geometry.append(Frame(frame_id, float(timestamp), path))
    if not geometry:
        raise ValueError(f"No decoded video frames: {video_path}")
    return (FrameSet(video_path, geometry, [frame.frame_id for frame in geometry]),
            FrameSet(video_path, tracked, [frame.frame_id for frame in tracked]))


def _extract_frames(video_path, frames_dir, keyframe_interval, *, tracking):
    if type(keyframe_interval) is not int or keyframe_interval <= 0:
        raise ValueError("keyframe_interval must be a positive integer")

    video_path = Path(video_path).expanduser().resolve()
    frames_dir = Path(frames_dir).expanduser().resolve()
    if frames_dir.exists() and any(frames_dir.iterdir()):
        raise FileExistsError(f"frames_dir must be empty: {frames_dir}")

    frames = []
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream: {video_path}")
        frames_dir.mkdir(parents=True, exist_ok=True)
        for frame_id, decoded in enumerate(container.decode(video=0)):
            if frame_id % keyframe_interval:
                continue
            timestamp_s = decoded.time
            if timestamp_s is None:
                raise ValueError(f"Missing presentation timestamp at frame {frame_id}")
            image = decoded.to_image()
            if tracking:
                image_path = frames_dir / f"{len(frames):06d}.jpg"
                image.save(image_path, quality=95, subsampling=0)
            else:
                image_path = frames_dir / f"frame_{frame_id:06d}.png"
                image.save(image_path)
            frames.append(Frame(frame_id, timestamp_s, image_path))

    if not frames:
        raise ValueError(f"No decoded video frames: {video_path}")
    return FrameSet(video_path, frames, [frame.frame_id for frame in frames])
