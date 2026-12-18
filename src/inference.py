"""CPU inference for the fine-tuned four-intent light classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.data_preparation import ROOT, TARGET_INTENTS, normalize_utterance

LOCAL_MODEL = ROOT / "models" / "distilberturk-best"
HUB_MANIFEST = ROOT / "model_hub.json"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json")
MAX_LENGTH = 64


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    probabilities: dict[str, float]


def model_location(local: Path = LOCAL_MODEL, manifest: Path = HUB_MANIFEST) -> tuple[str, str | None, bool]:
    """Prefer the local checkpoint, then use the verified, pinned Hub revision."""
    if local.exists():
        missing = [name for name in MODEL_FILES if not (local / name).is_file()]
        if missing:
            raise RuntimeError(f"Local model at {local} is incomplete. Missing: {', '.join(missing)}.")
        return str(local), None, True
    if manifest.is_file():
        try:
            info = json.loads(manifest.read_text(encoding="utf-8"))
            repo, revision = info["repo_id"], info["revision"]
            if not isinstance(repo, str) or "/" not in repo or not isinstance(revision, str) or len(revision) != 40:
                raise ValueError("invalid repository ID or revision")
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Invalid verified model manifest at {manifest}: {exc}") from exc
        return repo, revision, False
    raise RuntimeError(
        f"No local fine-tuned model at {local} and no verified {manifest.name}. "
        "Restore the CP3 checkpoint or publish it with python -m src.publish_model --publish."
    )


class LightClassifier:
    """Load once per process or Streamlit resource and reuse for predictions."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model.to("cpu").eval()
        self.tokenizer = tokenizer
        mapping = {int(key): value for key, value in model.config.id2label.items()}
        if set(mapping) != set(range(4)) or set(mapping.values()) != set(TARGET_INTENTS):
            raise ValueError(f"Checkpoint must contain the four supported intent labels, got {mapping}.")
        self.labels = [mapping[index] for index in range(4)]

    @classmethod
    def load(cls) -> "LightClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source, revision, local_only = model_location()
        options = {"local_files_only": local_only}
        if revision:
            options["revision"] = revision
        try:
            tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
            model = AutoModelForSequenceClassification.from_pretrained(source, **options)
            return cls(model, tokenizer)
        except Exception as exc:
            raise RuntimeError(f"Could not load the fine-tuned model from {source}: {exc}") from exc

    def predict_many(self, texts: Sequence[str]) -> list[Prediction]:
        import torch

        cleaned = [normalize_utterance(text) for text in texts]
        if any(not text for text in cleaned):
            raise ValueError("Enter a command containing more than whitespace.")
        if not cleaned:
            return []
        inputs = self.tokenizer(
            cleaned, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(**inputs).logits.float(), dim=-1).cpu().tolist()
        if any(len(values) != len(self.labels) for values in probabilities):
            raise RuntimeError("Model output does not match the four intent labels.")
        return [
            Prediction(
                intent=self.labels[max(range(len(values)), key=values.__getitem__)],
                confidence=max(values),
                probabilities=dict(zip(self.labels, values)),
            )
            for values in probabilities
        ]

    def predict(self, text: str) -> Prediction:
        return self.predict_many([text])[0]
