import hashlib
from pathlib import Path
import subprocess

import pytest

from scripts.download_example_data import get_video, venice_file, verify_video


def test_resolve_and_reuse_only_verified_venice_file(tmp_path, monkeypatch):
    video_bytes = b"A synthetic Venice source fixture"
    digest = hashlib.md5(video_bytes, usedforsecurity=False).hexdigest()
    entry = {
        "id": 44469489, "name": "Walking Tour Venice.mp4", "computed_md5": digest,
        "size": len(video_bytes), "download_url": "https://ndownloader.figshare.com/files/44469489",
    }
    article = {"files": [{"name": "Walking Tour London.mp4"}, entry]}
    source = tmp_path / "wtours_venice.mp4"
    source.write_bytes(video_bytes)

    def should_not_download(*args, **kw):
        raise AssertionError("A verified cached file must not be downloaded again")

    monkeypatch.setattr("scripts._download.subprocess.run", should_not_download)
    assert get_video(tmp_path, venice_file(article)) == (source, digest)


def test_preexisting_file_with_correct_size_still_needs_md5(tmp_path):
    source = tmp_path / "wtours_venice.mp4"
    source.write_bytes(b"invalid")
    expected = hashlib.md5(b"correct", usedforsecurity=False).hexdigest()
    with pytest.raises(ValueError, match="MD5 mismatch"):
        verify_video(source, {"size": 7, "supplied_md5": expected})


def test_download_resumes_after_curl_advances_the_partial_file(tmp_path, monkeypatch):
    video = b"source-video-bytes"
    digest = hashlib.md5(video, usedforsecurity=False).hexdigest()
    entry = {
        "size": len(video), "computed_md5": digest,
        "download_url": "https://ndownloader.figshare.com/files/44469489",
    }

    def fake_curl(argv, *, check):
        assert check and argv[0] == "curl" and "--continue-at" in argv
        output = Path(argv[argv.index("--output") + 1])
        if not output.exists():
            output.write_bytes(video[:7])
            raise subprocess.CalledProcessError(18, argv)
        assert output.read_bytes() == video[:7]
        with output.open("ab") as stream:
            stream.write(video[7:])

    monkeypatch.setattr(subprocess, "run", fake_curl)
    source, actual = get_video(tmp_path, entry)
    assert source.read_bytes() == video
    assert actual == digest
