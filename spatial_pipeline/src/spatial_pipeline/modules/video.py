"""Cut RGB video while preserving presentation order."""

from pathlib import Path
import subprocess

import av


def make_clip(
    ffmpeg: str, source: Path, output: Path, start: float, duration: float, copy: bool,
    *, preserve_timing: bool = False,
) -> dict:
    temporary = output.with_suffix(".tmp.mp4")
    codec = ["-c:v", "copy"] if copy else [
        "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    timing = ["-vsync", "0"] if preserve_timing else []
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", str(start), "-i", str(source), "-t", str(duration),
        "-map", "0:v:0", "-an", "-sn", "-dn", *codec, *timing, "-movflags", "+faststart", str(temporary),
    ], check=True)
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
        "-threads", "4", "-i", str(temporary), "-map", "0:v:0", "-f", "null", "-",
    ], check=True)
    with av.open(str(temporary)) as video:
        stream = video.streams.video[0]
        actual_duration = video.duration / av.time_base
        if abs(actual_duration - duration) > 0.5:
            raise ValueError(f"Unexpected clip duration {actual_duration:.3f} s in {temporary}")
        metadata = {
            "file": output.name, "source_start_s": start, "requested_duration_s": duration,
            "duration_s": actual_duration, "codec": stream.codec_context.name,
            "width": stream.width, "height": stream.height, "fps": str(stream.average_rate),
            "reported_frames": stream.frames, "fully_decoded": True,
        }
    temporary.replace(output)
    return metadata


def video_duration(path: Path) -> float:
    """Read the first video stream's duration, using decoded timestamps when needed."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        if stream.duration and stream.time_base:
            return float(stream.duration * stream.time_base)
        origin = end = None
        for frame in container.decode(stream):
            if frame.time is None:
                raise ValueError(f"Missing presentation timestamp in {path}")
            if origin is None:
                origin = frame.time
            end = frame.time + (frame.duration or 0) * float(frame.time_base)
        if origin is None or end <= origin:
            raise ValueError(f"No positive video duration for {path}")
        return end - origin
