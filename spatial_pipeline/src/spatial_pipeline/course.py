"""Run the course's single-GPU batch and build one portable training dataset."""

from collections import Counter
from dataclasses import asdict, replace
import fcntl
from hashlib import sha256
import json
import logging
from math import ceil
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
import time

import yaml

from spatial_pipeline.course_config import CourseConfig
from spatial_pipeline.modules.video import make_clip, video_duration
from spatial_pipeline.pipeline import run_object_rgb_sam31
from spatial_pipeline.qa.dataset import file_sha256, portable_path, read_json, write_json
from spatial_pipeline.qa.generate import generate
from spatial_pipeline.qa.llamafactory import write_sharegpt


logger = logging.getLogger(__name__)
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm"}


def _digest(value) -> str:
    return sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()


def _write_state(path: Path, state: dict) -> None:
    pending = path.with_suffix(".tmp")
    write_json(pending, state)
    pending.replace(path)


def _perception_key(config: CourseConfig) -> str:
    settings = asdict(config.perception)
    del settings["output_dir"], settings["video_path"]
    models = []
    for module in (config.perception.depth, config.perception.pose, config.perception.sam31,
                   config.perception.captioner):
        path = module.model_path
        if path is None:
            continue
        files = [path] if path.is_file() else sorted(p for p in path.glob("*") if p.is_file())
        models.extend((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
    package = Path(__file__).parent
    code = [package / name for name in ("pipeline.py", "export.py", "contracts.py")]
    code.extend(sorted((package / "modules").glob("*.py")))
    code.extend(sorted((package / "prompts").glob("*.txt")))
    return _digest([settings, models, [file_sha256(p) for p in code],
                    config.clip_duration_s, config.tracking_fps, config.geometry_fps])


def _archive(path: Path, output: Path) -> Path:
    attempts = output / "previous_attempts"
    attempts.mkdir(exist_ok=True)
    destination = Path(mkdtemp(prefix=path.name + "-", dir=attempts)) / path.name
    path.rename(destination)
    return destination


def _completed(clip_dir: Path) -> dict | None:
    completed = clip_dir / "completed.json"
    if not completed.is_file():
        return None
    row = read_json(completed)
    required = (clip_dir / "metadata.json", clip_dir / "tracking.json", clip_dir / "video.mp4")
    if not all(p.is_file() for p in required):
        return None
    metadata, tracking, video = required
    if file_sha256(metadata) != row["metadata_sha256"] or file_sha256(video) != row["video_sha256"]:
        return None
    info, tracks = read_json(metadata), read_json(tracking)
    paths = [f[key] for f in info["frames"] for key in ("image_path", "depth_path")]
    paths.extend(f["image_path"] for f in tracks["frames"])
    paths.extend(o["mask_path"] for t in tracks["tracks"] for o in t["observations"])
    return row if all((clip_dir / portable_path(p)).is_file() for p in paths) else None


def _process_clip(config, source, clip_dir, start, end, source_duration) -> dict:
    ready = _completed(clip_dir)
    if ready is not None:
        return ready | {"resumed": True}
    if clip_dir.exists():
        _archive(clip_dir, config.output_dir)
    clip_dir.mkdir()
    video = clip_dir / "video.mp4"
    if start == 0 and end == source_duration and source.suffix.lower() == ".mp4":
        shutil.copyfile(source, video)
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        make_clip(ffmpeg, source, video, start, end - start, copy=False, preserve_timing=True)
    began = time.perf_counter()
    perception = replace(config.perception, video_path=video, output_dir=clip_dir)
    metadata = run_object_rgb_sam31(perception, (config.tracking_fps, config.geometry_fps))
    ready = {"metadata_sha256": file_sha256(metadata), "video_sha256": file_sha256(video),
             "elapsed_seconds": time.perf_counter() - began}
    _write_state(clip_dir / "completed.json", ready)
    return ready | {"resumed": False}


def _build_dataset(config: CourseConfig, successful: list[dict]) -> dict:
    output = config.output_dir
    destination = output / "dataset"
    unique = {}
    for clip in successful:
        unique.setdefault(clip["video_sha256"], clip)
    clips = list(unique.values())
    signature = _digest([asdict(config.qa), [
        (clip["metadata_sha256"], clip["video_sha256"], clip["source"], clip["source_start_s"], clip["source_end_s"])
        for clip in clips
    ], *(file_sha256(Path(__file__).parent / "qa" / name)
         for name in ("generate.py", "source.py", "templates.py", "geometry.py", "llamafactory.py"))])
    manifest_file = destination / "manifest.json"
    if manifest_file.is_file():
        manifest = read_json(manifest_file)
        if (
            manifest.get("signature") == signature
            and manifest.get("artifact_sha256")
            and all((destination / portable_path(name)).is_file()
                    and file_sha256(destination / portable_path(name)) == digest
                    for name, digest in manifest["artifact_sha256"].items())
        ):
            return manifest
    with TemporaryDirectory(prefix=".course-dataset-", dir=output) as temp:
        staging = Path(temp) / "dataset"
        generate([(output / c["clip_dir"] / "metadata.json", output / c["clip_dir"] / "video.mp4") for c in clips],
                 staging, config.qa)
        manifest = read_json(staging / "manifest.json")
        pairs = read_json(staging / "qa_pairs.json")
        for source, clip in zip(manifest["sources"], clips, strict=True):
            source.update({key: clip[key] for key in ("source", "source_sha256", "source_start_s",
                                                      "source_end_s", "clip_dir")})
        manifest.update({
            "signature": signature,
            "status": "ready" if pairs else "empty",
            "task_distribution": dict(Counter(row["task"] for row in pairs)),
            "video_paths": sorted({row["video_path"] for row in pairs}),
        })
        if pairs:
            write_sharegpt(staging, "spatial_qa", ((row, row["video_path"]) for row in pairs))
            manifest["dataset_name"] = "spatial_qa"
            manifest["artifact_sha256"] = {
                path: file_sha256(staging / path)
                for path in ["qa_pairs.json", "train.json", "dataset_info.json", *manifest["video_paths"]]
            }
        write_json(staging / "manifest.json", manifest)
        archive = None
        if destination.exists():
            archive = _archive(destination, output)
        try:
            staging.rename(destination)
        except OSError:
            if archive is not None:
                archive.rename(destination)
            raise
    return manifest


def run_course(config: CourseConfig) -> dict:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_course(config)


def _run_course(config: CourseConfig) -> dict:
    output = config.output_dir
    summary_path = output / "run_summary.json"
    summary = {"status": "running", "clips": [], "duplicate_inputs": [], "failed_inputs": []}
    try:
        settings = json.loads(json.dumps(asdict(config), default=str))
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        if not config.input_dir.is_dir():
            raise ValueError(f"Input video directory does not exist: {config.input_dir}")
        perception_key = _perception_key(config)
        seen = {}
        for source in sorted(config.input_dir.iterdir()):
            if (source.suffix.lower() not in VIDEO_EXTENSIONS or not source.is_file()
                or source.resolve().is_relative_to(output)):
                continue
            try:
                digest = file_sha256(source)
                if digest in seen:
                    summary["duplicate_inputs"].append({"source": source.name, "duplicate_of": seen[digest]})
                    continue
                seen[digest] = source.name
                duration = video_duration(source)
            except Exception as error:
                logger.exception("Cannot read source video %s", source.name)
                summary["failed_inputs"].append({"source": source.name, "error": str(error)})
                continue
            for index in range(ceil(duration / config.clip_duration_s)):
                start = index * config.clip_duration_s
                end = min(start + config.clip_duration_s, duration)
                if end <= start:
                    continue
                key = _digest([digest, start, end, perception_key])[:24]
                clip_dir = output / "clips" / ("clip_" + key)
                clip_dir.parent.mkdir(exist_ok=True)
                row = {"source": source.name, "source_sha256": digest, "source_start_s": start,
                       "source_end_s": end, "clip_dir": clip_dir.relative_to(output).as_posix()}
                logger.info("Processing %s %.3f–%.3f s", source.name, start, end)
                try:
                    row.update(_process_clip(config, source, clip_dir, start, end, duration), status="completed")
                    logger.info("%s %s", "Reused" if row["resumed"] else "Completed", clip_dir.name)
                except Exception as error:
                    row.update(status="failed", error=f"{type(error).__name__}: {error}")
                    logger.exception("Failed clip %s", clip_dir.name)
                summary["clips"].append(row)
                _write_state(summary_path, summary)
        successful = [c for c in summary["clips"] if c["status"] == "completed"]
        manifest = _build_dataset(config, successful)
        summary["dataset"] = {"path": "dataset", "status": manifest["status"], "samples": manifest["samples"],
                              "unique_videos": manifest["unique_videos"], "task_distribution": manifest["task_distribution"]}
        summary["status"] = (
            "empty_dataset" if not manifest["samples"] else
            "completed_with_failures" if len(successful) != len(summary["clips"]) or summary["failed_inputs"] else
            "completed"
        )
        if not manifest["samples"]:
            logger.error("No QA samples were generated; see dataset/manifest.json and run_summary.json")
        logger.info("Course status %s, %d QA samples", summary["status"], manifest["samples"])
        return summary
    except BaseException as error:
        summary["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _write_state(summary_path, summary)
