"""Run SAM 3.1 alone and write a debug overlay plus reusable tracking assets."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from spatial_pipeline.config import Sam31Config
from spatial_pipeline.contracts import FrameSet
from spatial_pipeline.modules.dataloader import extract_tracking_frames
from spatial_pipeline.modules.sam31 import TrackingResult, track_video, write_tracking_metadata


def write_overlay(output: Path, frames: FrameSet, result: TrackingResult) -> Path:
    by_frame = defaultdict(list)
    for track in result.tracks:
        color = tuple(72 + value % 152 for value in hashlib.blake2s(track.object_id.encode(), digest_size=3).digest())
        native_label = f"{track.concept} {track.object_id}"
        for frame_id, observation in track.observations.items():
            by_frame[frame_id].append((native_label, color, observation))

    final = output / "tracking_overlay.mp4"
    temporary = final.with_suffix(".tmp.mp4")
    timestamps = [frame.timestamp_s for frame in frames.frames]
    duration = timestamps[-1] - timestamps[0]
    rate = Fraction((len(timestamps) - 1) / duration).limit_denominator(1000) if duration > 0 else Fraction(5)
    time_base = Fraction(1, 90_000)
    with Image.open(frames.frames[0].image_path) as source:
        width, height = source.size
    with av.open(str(temporary), "w") as movie:
        stream = movie.add_stream("libx264", rate=rate, options={"preset": "fast", "crf": "19"})
        stream.width, stream.height = width + width % 2, height + height % 2
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = time_base
        previous_pts = -1
        for frame in frames.frames:
            with Image.open(frame.image_path) as source:
                rgb = source.convert("RGB")
            visible = by_frame[frame.frame_id]
            for _, color, observation in visible:
                with Image.open(observation.mask_path) as mask:
                    rgb.paste(color, mask=mask.convert("L").point(lambda pixel: pixel // 3))
            draw = ImageDraw.Draw(rgb)
            for label, color, observation in visible:
                draw.rectangle(observation.box_xyxy, outline=color, width=2)
                x, y = observation.box_xyxy[:2]
                draw.text((x, max(0, y - 13)), label, fill="white", stroke_width=2, stroke_fill="black")
            draw.text((8, 8), f"Frame {frame.frame_id} | {frame.timestamp_s:.3f} s",
                      fill="white", stroke_width=2, stroke_fill="black")
            preview = av.VideoFrame.from_ndarray(np.asarray(rgb), format="rgb24")
            preview.pts = max(round((frame.timestamp_s - timestamps[0]) / time_base), previous_pts + 1)
            preview.time_base = time_base
            previous_pts = preview.pts
            for packet in stream.encode(preview):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    with av.open(str(temporary)) as movie:
        if sum(1 for _ in movie.decode(video=0)) != len(frames.frames):
            raise RuntimeError("The decoded overlay does not cover every tracking frame")
    temporary.replace(final)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--interval", type=int, default=12)
    parser.add_argument("--max-objects", type=int, default=64)
    args = parser.parse_args()
    concepts = tuple(dict.fromkeys(" ".join(p.casefold().split()) for p in args.prompt))
    if not all(concepts) or args.interval < 1 or args.max_objects < 1:
        parser.error("prompts must be nonempty; interval and max objects must be positive")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    config = Sam31Config(args.model_path, args.device, args.interval, args.max_objects, len(concepts), 1)
    frames = extract_tracking_frames(args.video, output / "tracking_frames", args.interval)
    result = track_video(frames, concepts, output / "masks", config)
    metadata = write_tracking_metadata(output, frames, result)
    video = write_overlay(output, frames, result)
    print(f"Tracked {len(result.tracks)} objects across {len(frames.frames)} frames")
    print(metadata)
    print(video)


if __name__ == "__main__":
    main()
