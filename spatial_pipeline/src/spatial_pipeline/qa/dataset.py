"""Canonical record validation and portable, atomic dataset output."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory

from spatial_pipeline.qa.config import TASKS


CATEGORIES = {
    "T2": ("front-left", "front-right", "back-left", "back-right"),
    "T3": ("forward", "backward", "left", "right"),
    "T4": ("straight", "left turn", "right turn", "u-turn"),
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if value != path.as_posix() or value == "." or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a normalized relative path, got {value!r}")
    if any(char in value for char in "\\:\x00"):
        raise ValueError(f"Expected a portable path, got {value!r}")
    return path


def copy_video(source: Path, output: Path, digest: str) -> str:
    relative = f"videos/{digest}{source.suffix.lower()}"
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
        if file_sha256(target) != digest:
            raise ValueError(f"Video changed during dataset export: {source}")
    return relative


@contextmanager
def new_dataset(output: Path):
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        yield staging
        staging.rename(output)


def validate_record(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("Every QA record must be an object")
    for field in ("id", "video_path", "task", "question", "answer", "answer_type"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"QA record has a missing or invalid {field!r}")
    if not isinstance(record.get("metadata"), dict):
        raise ValueError("QA record metadata must be an object")
    portable_path(record["video_path"])
    task, answer = record["task"], record["answer"]
    if task not in TASKS:
        raise ValueError(f"Unknown QA task: {task}")
    if "<video>" in record["question"] or "<video>" in answer:
        raise ValueError("Canonical question and answer must contain plain text")
    if task == "T1":
        if record["answer_type"] != "numeric" or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", answer) is None:
            raise ValueError("T1 must have a nonnegative numeric answer string")
    elif record["answer_type"] != "categorical" or answer not in CATEGORIES[task]:
        raise ValueError(f"Invalid categorical answer for {task}: {answer!r}")
