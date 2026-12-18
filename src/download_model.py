"""Download the published checkpoint pinned and verified by publish_model."""

import json
import shutil
import tempfile
from pathlib import Path

from src.evaluate import file_sha256
from src.inference import HUB_MANIFEST, LOCAL_MODEL, MODEL_FILES


def download_model(manifest: Path = HUB_MANIFEST, destination: Path = LOCAL_MODEL) -> None:
    from huggingface_hub import hf_hub_download

    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Move it aside before downloading.")
    if not manifest.is_file():
        raise FileNotFoundError(f"No verified {manifest.name}. Publish the checkpoint first.")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    repo, revision, hashes = info["repo_id"], info["revision"], info["sha256"]
    if not isinstance(repo, str) or "/" not in repo or len(revision) != 40 or not all(n in hashes for n in MODEL_FILES):
        raise ValueError("Invalid verified model manifest.")
    with tempfile.TemporaryDirectory() as cache:
        files = {}
        for name in MODEL_FILES:
            path = Path(hf_hub_download(repo, name, revision=revision, token=False, cache_dir=cache))
            if file_sha256(path) != hashes[name]:
                raise ValueError(f"Downloaded {name} failed SHA-256 verification.")
            files[name] = path
        destination.mkdir(parents=True)
        for name, path in files.items():
            shutil.copy2(path, destination / name)


if __name__ == "__main__":
    try:
        download_model()
        print(f"Verified checkpoint downloaded to {LOCAL_MODEL}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Model download failed: {exc}") from exc
