"""Resume an official download when curl writes bytes before being disconnected."""

from pathlib import Path
import subprocess


def download_with_resume(url: str, partial: Path, expected_size: int | None) -> None:
    command = [
        "curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
        "--continue-at", "-", "--output", str(partial), url,
    ]
    offset = partial.stat().st_size if partial.is_file() else 0
    while expected_size is None or offset < expected_size:
        try:
            subprocess.run(command, check=True)
            return
        except subprocess.CalledProcessError:
            if not partial.is_file():
                raise
            received = partial.stat().st_size
            if received <= offset:
                raise
            offset = received
            print(f"Connection interrupted. Resuming {partial.name} at byte {offset}.", flush=True)
