"""Export canonical QA collections as LLaMA-Factory ShareGPT Video-QA."""

import argparse
from collections import Counter
from pathlib import Path
import re

from spatial_pipeline.qa.dataset import (
    copy_video, file_sha256, new_dataset, portable_path, read_json, validate_record, write_json,
)


def write_sharegpt(output: Path, dataset_name: str, samples) -> None:
    """Write ShareGPT rows using paths already placed in the destination dataset."""
    write_json(output / "train.json", [
        {
            "messages": [
                {"role": "user", "content": "<video>" + record["question"]},
                {"role": "assistant", "content": record["answer"]},
            ],
            "videos": [video_path],
        } for record, video_path in samples
    ])
    write_json(output / "dataset_info.json", {dataset_name: {
        "file_name": "train.json",
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "videos": "videos"},
        "tags": {
            "role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant",
        },
    }})


def export(collections, output: Path, dataset_name: str, sample_ids: set[str] | None = None):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", dataset_name):
        raise ValueError("dataset_name must contain only letters, digits, underscores, and hyphens")
    records, sources, seen = [], [], set()
    for collection in collections:
        canonical = read_json(collection)
        if not isinstance(canonical, list):
            raise ValueError(f"Expected a canonical JSON array: {collection}")
        selected = 0
        for record in canonical:
            validate_record(record)
            qa_id = record["id"]
            if sample_ids is not None and qa_id not in sample_ids:
                continue
            if qa_id in seen:
                raise ValueError(f"Duplicate selected QA ID: {qa_id}")
            seen.add(qa_id)
            records.append((record, collection.parent / portable_path(record["video_path"])))
            selected += 1
        sources.append({
            "canonical_file": collection.name, "canonical_sha256": file_sha256(collection),
            "selected_samples": selected,
        })
    if sample_ids is not None and sample_ids - seen:
        raise ValueError(f"Unknown selected QA IDs: {', '.join(sorted(sample_ids - seen))}")
    if not records:
        raise ValueError("The selection contains no QA records")

    relocated, video_paths, samples = {}, {}, []
    with new_dataset(output) as staging:
        for record, source in records:
            if source not in relocated:
                digest = file_sha256(source)
                if digest not in video_paths:
                    video_paths[digest] = copy_video(source, staging, digest)
                relocated[source] = video_paths[digest]
            samples.append((record, relocated[source]))
        write_sharegpt(staging, dataset_name, samples)
        manifest = {
            "dataset_name": dataset_name, "samples": len(samples), "unique_videos": len(video_paths),
            "task_distribution": dict(Counter(record["task"] for record, _ in records)),
            "selected_qa_ids": [record["id"] for record, _ in records],
            "sources": sources, "video_sha256": {path: digest for digest, path in video_paths.items()},
        }
        write_json(staging / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-name", default="spatial_qa")
    parser.add_argument("--ids", type=Path, help="JSON array of canonical QA IDs to export")
    args = parser.parse_args()
    ids = None
    if args.ids is not None:
        selected = read_json(args.ids)
        if not isinstance(selected, list) or not all(isinstance(value, str) and value for value in selected):
            parser.error("--ids must contain a JSON array of nonempty strings")
        if len(set(selected)) != len(selected):
            parser.error("--ids must contain unique IDs")
        ids = set(selected)
    result = export(args.canonical, args.output, args.dataset_name, ids)
    print(f"{result['samples']} samples, {result['unique_videos']} unique videos")


if __name__ == "__main__":
    main()
