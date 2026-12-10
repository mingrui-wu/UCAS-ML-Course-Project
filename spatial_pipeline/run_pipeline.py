"""Run a configured annotation workflow and record its execution."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import re
import sys
import time

import spatial_pipeline
from spatial_pipeline.config import load_config
from spatial_pipeline.pipeline import run_pipeline


def _source_hashes() -> dict[str, str]:
    """Record the code and prompt resources actually imported for this run."""
    package = Path(spatial_pipeline.__file__).resolve().parent
    paths = [*package.rglob("*.py"), *package.glob("prompts/*.txt")]
    hashes = {
        f"spatial_pipeline/{path.relative_to(package).as_posix()}":
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    hashes["run_pipeline.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashes


def _package_versions() -> dict[str, str]:
    """Record the first visible distribution when a venv inherits packages."""
    packages = {}
    names = set()
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized not in names:
            packages[name] = distribution.version
            names.add(normalized)
    return packages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Pipeline YAML configuration")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = config.output_dir
    if config.pipeline == "course":
        from spatial_pipeline.course import run_course

        output.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")],
            force=True,
        )
        logging.captureWarnings(True)
        return 0 if run_course(config)["status"] == "completed" else 1
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output_dir must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "run.json"
    record = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config.expanduser().resolve()),
        "config": asdict(config),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "packages": _package_versions(),
        "source_sha256": _source_hashes(),
    }
    with record_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        stream.write("\n")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log", mode="x", encoding="utf-8")],
        force=True,
    )
    logging.captureWarnings(True)
    logger = logging.getLogger("spatial_pipeline.run")
    started = time.perf_counter()
    try:
        result = run_pipeline(config)
        record["status"] = "completed"
        record["metadata_path"] = result.relative_to(output).as_posix()
        logger.info("Pipeline completed: %s", result)
    except BaseException as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        logger.exception("Pipeline failed")
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["elapsed_seconds"] = time.perf_counter() - started
        record_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        logging.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
