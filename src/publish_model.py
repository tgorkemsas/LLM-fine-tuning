"""Publish the existing checkpoint to the signed-in user's Hugging Face account."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from src.evaluate import file_sha256
from src.inference import HUB_MANIFEST, LOCAL_MODEL, MODEL_FILES
from src.data_preparation import ROOT

REPO_NAME = "turkish-smart-home-light-distilberturk"
CARD = ROOT / "report" / "model_card.md"


def publish() -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download

    missing = [name for name in MODEL_FILES if not (LOCAL_MODEL / name).is_file()]
    if missing or not CARD.is_file():
        raise RuntimeError(f"Local checkpoint or model card is missing. Missing files: {missing}.")
    if not get_token():
        raise RuntimeError("Sign in with hf auth login using a token with write access, then retry.")
    api = HfApi()
    try:
        account = api.whoami()["name"]
    except Exception as exc:
        raise RuntimeError("Sign in with hf auth login using a token with write access, then retry.") from exc
    repo_id = f"{account}/{REPO_NAME}"
    # Refuse to overwrite an existing repository without a separate review.
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=False)
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(LOCAL_MODEL / name)) for name in MODEL_FILES]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(CARD)))
    commit = api.create_commit(repo_id=repo_id, repo_type="model", operations=operations,
                               commit_message="Publish fine-tuned Turkish light classifier")
    # Download anonymously into a fresh cache to verify public access and exact bytes.
    hashes = {}
    with tempfile.TemporaryDirectory() as cache:
        for name in MODEL_FILES:
            downloaded = Path(hf_hub_download(repo_id, name, revision=commit.oid, token=False, cache_dir=cache))
            hashes[name] = file_sha256(LOCAL_MODEL / name)
            if file_sha256(downloaded) != hashes[name]:
                raise RuntimeError(f"Published {name} differs from the local checkpoint.")
    info = {"repo_id": repo_id, "revision": commit.oid, "sha256": hashes}
    HUB_MANIFEST.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Create a public model repository and verify its files.")
    args = parser.parse_args()
    if not args.publish:
        parser.error("Use --publish to explicitly create the public repository.")
    try:
        print(json.dumps(publish(), indent=2))
    except Exception as exc:
        parser.exit(1, f"Publication failed: {exc}\n")


if __name__ == "__main__":
    main()
