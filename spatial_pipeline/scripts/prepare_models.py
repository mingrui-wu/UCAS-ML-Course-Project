"""Download the pinned official course models into local checkpoint directories."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError

if __package__:
    from ._download import download_with_resume
else:
    from _download import download_with_resume


MODELS = {
    "moge": ("Ruicheng/moge-2-vitl", "39c4d5e957afe587e04eec59dc2bcc3be5ecd968", "moge-2-vitl", "model.pt"),
    "da3": ("depth-anything/DA3NESTED-GIANT-LARGE-1.1", "b2359bdf726fb44ef62acca04d629dcf158053e7",
            "da3-nested-giant-large-1.1", None),
    "qwen": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5",
             "qwen2.5-vl-7b-instruct", None),
    "sam31": ("facebook/sam3.1", "daa63191845a41281374e725f4c9e51c7a824460",
              "sam3.1", "sam3.1_multiplex.pt"),
}
MODELSCOPE_SAM31 = "616acbee0b9ed4177f1f389e3c13594a0a1f6398"
SAM31_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def modelscope_sam31(destination: Path) -> tuple[Path, str]:
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / "sam3.1_multiplex.pt"
    partial = file.with_suffix(".pt.part")
    query = urlencode({"Revision": MODELSCOPE_SAM31, "FilePath": file.name})
    url = f"https://www.modelscope.cn/api/v1/models/facebook/sam3.1/repo?{query}"
    with (destination / ".download.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if file.is_file() and sha256(file) == SAM31_SHA256:
            return file, url
        if not partial.is_file() or partial.stat().st_size != 3_502_755_717:
            download_with_resume(url, partial, 3_502_755_717)
        if sha256(partial) != SAM31_SHA256:
            partial.unlink()
            raise ValueError("ModelScope SAM 3.1 checkpoint SHA256 mismatch")
        partial.replace(file)
        return file, url


def prepare_model(root: Path, name: str, sam31_source: str) -> None:
    repo, revision, folder, filename = MODELS[name]
    local = root / folder
    # Public checkpoints require no account credentials. SAM uses the locally
    # authenticated Hugging Face session and the official gated repository.
    token = True if name == "sam31" else False
    print(f"Preparing {repo}@{revision} in {local}", flush=True)
    source = {"service": "huggingface", "revision": revision}
    try:
        if filename is not None:
            if name == "sam31" and sam31_source == "modelscope":
                model_file, url = modelscope_sam31(local)
                source = {"service": "modelscope", "revision": MODELSCOPE_SAM31, "url": url}
            else:
                model_file = Path(hf_hub_download(
                    repo, filename, revision=revision, token=token, local_dir=local,
                ))
            checksum = sha256(model_file)
            if name == "sam31" and checksum != SAM31_SHA256:
                raise ValueError(f"Official SAM 3.1 checkpoint SHA256 mismatch: {model_file}")
            artifacts = {filename: {"sha256": checksum, "bytes": model_file.stat().st_size}}
        else:
            snapshot_download(
                repo, revision=revision, token=token, local_dir=local, max_workers=2,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
            )
            artifacts = {
                str(path.relative_to(local)): {"bytes": path.stat().st_size}
                for path in sorted(local.rglob("*"))
                if path.is_file() and ".cache" not in path.relative_to(local).parts
                and path.name != "source.json"
            }
            if not artifacts or not any(path.endswith(".safetensors") for path in artifacts):
                raise ValueError(f"No model weights were downloaded for {repo}")
    except GatedRepoError as exc:
        raise SystemExit(
            f"{repo} is gated. Request access at https://huggingface.co/{repo}, "
            "then run hf auth login with the approved account and retry."
        ) from exc
    except LocalTokenNotFoundError as exc:
        raise SystemExit(
            "SAM 3.1 requires a Hugging Face login with access to https://huggingface.co/facebook/sam3.1. "
            "After approval, run hf auth login and retry."
        ) from exc
    metadata = local / "source.json"
    temporary = metadata.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"repo": repo, "revision": revision, "source": source, "files": artifacts}, indent=2) + "\n")
    temporary.replace(metadata)
    print(f"Prepared {repo} in {local}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("ckpts"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--sam31-source", choices=("huggingface", "modelscope"), default="huggingface",
        help="Download the identical SAM 3.1 checkpoint from the chosen official repository",
    )
    args = parser.parse_args()
    for name in dict.fromkeys(args.models):
        prepare_model(args.model_dir.resolve(), name, args.sam31_source)


if __name__ == "__main__":
    main()
