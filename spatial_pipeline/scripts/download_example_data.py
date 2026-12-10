"""Download only the official Venice walking tour and prepare course clips."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from spatial_pipeline.modules.video import make_clip

if __package__:
    from ._download import download_with_resume
else:
    from _download import download_with_resume


ARTICLE_ID = 25189275
DATASET = "https://uvaauas.figshare.com/articles/dataset/Dora_WalkingTours_Dataset_ICLR_2024_/25189275"
ARTICLE_METADATA = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"


def venice_file(article: dict) -> dict:
    matches = [
        file for file in article["files"]
        if "venice" in file["name"].casefold() and file["name"].casefold().endswith(".mp4")
        and not file.get("is_link_only")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one downloadable Venice MP4 in article {ARTICLE_ID}; found {len(matches)}")
    return matches[0]


def verify_video(path: Path, entry: dict) -> str | None:
    size = entry.get("size")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Incorrect Venice file size: {path}")
    expected = entry.get("computed_md5") or entry.get("supplied_md5")
    if expected:
        checksum = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest().lower() != expected.lower():
            raise ValueError(f"Official Venice MD5 mismatch: {path}")
    return expected


def get_video(output: Path, entry: dict) -> tuple[Path, str | None]:
    destination = output / "wtours_venice.mp4"
    with (output / ".download.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.is_file():
            try:
                return destination, verify_video(destination, entry)
            except ValueError as exc:
                print(f"{exc}. Downloading a replacement.", flush=True)
        partial = destination.with_suffix(".mp4.part")
        if not partial.is_file() or partial.stat().st_size != entry.get("size"):
            download_with_resume(entry["download_url"], partial, entry.get("size"))
        try:
            checksum = verify_video(partial, entry)
        except ValueError:
            partial.unlink()
            raise
        partial.replace(destination)
        return destination, checksum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/venice"))
    parser.add_argument("--short-start", type=float, default=60.0, help="Start time of the 30-second clip")
    parser.add_argument("--ffmpeg", help="FFmpeg executable (defaults to PATH or imageio-ffmpeg)")
    parser.add_argument(
        "--article-metadata", type=Path, help="Reuse metadata previously retrieved from the official Figshare API",
    )
    args = parser.parse_args()
    if not 0 <= args.short_start < float("inf"):
        parser.error("--short-start must be finite and nonnegative")
    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as exc:
            raise SystemExit("Install FFmpeg or imageio-ffmpeg, or set --ffmpeg") from exc
        ffmpeg = get_ffmpeg_exe()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_source = (
        urlopen(ARTICLE_METADATA, timeout=30) if args.article_metadata is None
        else args.article_metadata.open("rb")
    )
    with metadata_source as response:
        article = json.load(response)
    if article.get("id") != ARTICLE_ID:
        raise ValueError(f"Expected official Figshare article {ARTICLE_ID}")
    entry = venice_file(article)
    source, checksum = get_video(output, entry)
    print(f"Verified {source} ({source.stat().st_size} bytes, official MD5: {checksum})", flush=True)
    first_five_minutes = make_clip(ffmpeg, source, output / "wtours_venice_5min.mp4", 0, 300, copy=True)
    short = make_clip(ffmpeg, source, output / "wtours_venice_30s.mp4", args.short_start, 30, copy=False)
    provenance = {
        "dataset": DATASET, "api": ARTICLE_METADATA, "article_id": ARTICLE_ID,
        "title": article["title"], "doi": article.get("doi"), "version": article.get("version"),
        "authors": article.get("authors"), "license": article.get("license"),
        "file": entry, "verified_md5": checksum, "local_source": source.name,
        "clips": [first_five_minutes, short],
    }
    temporary = output / "source.json.tmp"
    temporary.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output / "source.json")
    print(f"Prepared both decodable clips in {output}", flush=True)


if __name__ == "__main__":
    main()
