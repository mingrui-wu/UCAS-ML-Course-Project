"""Inspect exported object annotations through a local, read-only web viewer."""

import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image


def load_metadata(path: Path) -> tuple[bytes, dict]:
    """Read one completed export; keep its contents unchanged for the page."""
    content = path.read_bytes()
    metadata = json.loads(content)
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError("Viewer requires object annotation schema_version: 1")
    for key in ("frames", "observations", "objects"):
        if not isinstance(metadata.get(key), list):
            raise ValueError(f"metadata.{key} must be a list")
    return content, metadata


def asset_path(root: Path, value: str) -> Path:
    """Resolve an exported asset without exposing files outside this result."""
    relative = Path(value)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Asset must be relative to the result directory: {value}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing result asset: {value}")
    return path


def mask_png(root: Path, observation: dict, frame: dict) -> bytes:
    """Encode the original bool grid as white pixels with a binary alpha mask."""
    path = asset_path(root, observation["mask_path"])
    if path.suffix == ".png":
        with Image.open(path) as image:
            mask = np.asarray(image)
    else:
        with path.open("rb") as stream:
            mask = np.load(stream, allow_pickle=False)
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError(f"Mask must be a 2D bool array: {observation['observation_id']}")
    with Image.open(asset_path(root, frame["image_path"])) as rgb:
        if mask.shape != (rgb.height, rgb.width):
            raise ValueError(f"Mask and RGB sizes differ: {observation['observation_id']}")
    png = Image.fromarray(mask.astype(np.uint8)).convert("P")
    png.putpalette([255, 255, 255, 255, 255, 255])
    buffer = BytesIO()
    png.save(buffer, format="PNG", bits=1, transparency=0)
    return buffer.getvalue()


def jpeg_preview(path: Path, box: list[float] | None = None) -> bytes:
    """Compress RGB for display; keep frame size or crop a small object preview."""
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    if box is not None:
        rgb = rgb.crop(tuple(round(value) for value in box))
        rgb.thumbnail((176, 132), Image.Resampling.LANCZOS)
        thumbnail = Image.new("RGB", (176, 132), (31, 41, 55))
        thumbnail.paste(rgb, ((176 - rgb.width) // 2, (132 - rgb.height) // 2))
        rgb = thumbnail
    buffer = BytesIO()
    rgb.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def make_handler(metadata_path: Path) -> type[BaseHTTPRequestHandler]:
    """Bind read-only result routes and a bounded encoded-image cache."""
    root = metadata_path.parent
    content, metadata = load_metadata(metadata_path)
    frames = {frame["frame_id"]: frame for frame in metadata["frames"]}
    observations = {item["observation_id"]: item for item in metadata["observations"]}
    page = (Path(__file__).resolve().parent / "viewer" / "index.html").read_bytes()

    @lru_cache(maxsize=32)
    def encoded_image(kind, identifier, sources):
        # Source paths and stat signatures invalidate cached data after asset changes.
        if kind == "frames":
            body = jpeg_preview(Path(sources[0][0]))
        elif kind == "thumbnails":
            body = jpeg_preview(Path(sources[0][0]), observations[identifier]["box_xyxy"])
        else:
            observation = observations[identifier]
            body = mask_png(root, observation, frames[observation["frame_id"]])
        return body, '"' + sha256(body).hexdigest() + '"'

    class ViewerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            frame_match = re.fullmatch(r"/frames/(\d+)\.(png|jpg)", path)
            mask_match = re.fullmatch(r"/(masks|thumbnails)/([^/]+)\.(png|jpg)", path)
            etag = None
            try:
                if path == "/":
                    body, content_type = page, "text/html; charset=utf-8"
                elif path == "/metadata.json":
                    body, content_type = content, "application/json; charset=utf-8"
                elif frame_match and int(frame_match[1]) in frames:
                    frame = frames[int(frame_match[1])]
                    source = asset_path(root, frame["image_path"])
                    if frame_match[2] == "png":
                        body = source.read_bytes()
                        etag = '"' + sha256(body).hexdigest() + '"'
                        content_type = "image/png"
                    else:
                        body, etag = encoded_image("frames", frame["frame_id"], self.signatures([source]))
                        content_type = "image/jpeg"
                elif (mask_match and mask_match[2] in observations
                      and (mask_match[1], mask_match[3]) in (("masks", "png"), ("thumbnails", "jpg"))):
                    kind, identifier = mask_match[1], mask_match[2]
                    observation = observations[identifier]
                    frame = frames[observation["frame_id"]]
                    sources = [asset_path(root, frame["image_path"])]
                    if kind == "masks":
                        sources.append(asset_path(root, observation["mask_path"]))
                    body, etag = encoded_image(kind, identifier, self.signatures(sources))
                    content_type = "image/png" if kind == "masks" else "image/jpeg"
                else:
                    self.send_error_json(404, f"Unknown result resource: {path}")
                    return
            except (OSError, ValueError, KeyError, EOFError) as error:
                self.log_error("%s: %s", type(error).__name__, error)
                self.send_error_json(500, str(error))
                return
            self.send_body(200, content_type, body, etag)

        @staticmethod
        def signatures(paths):
            signatures = []
            for path in paths:
                stat = path.stat()
                signatures.append((str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
            return tuple(signatures)

        def send_error_json(self, status: int, message: str):
            self.send_body(
                status, "application/json; charset=utf-8",
                json.dumps({"error": message}, ensure_ascii=False).encode("utf-8"),
            )

        def send_body(self, status: int, content_type: str, body: bytes, etag: str | None = None):
            if etag and self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, no-cache" if etag else "no-store")
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Switching frames can close an image request before it completes.
                pass

    return ViewerHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Exported metadata.json")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765)")
    args = parser.parse_args(argv)
    metadata_path = args.metadata.expanduser().resolve()
    handler = make_handler(metadata_path)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Viewer: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Metadata: {metadata_path}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
