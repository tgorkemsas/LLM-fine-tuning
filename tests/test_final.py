"""Offline tests for inference, light state and external evaluation."""

import csv
import json
from types import SimpleNamespace

import pytest
import torch

from src.data_preparation import TARGET_INTENTS
from src.evaluate import freeze_external, load_frozen_external, plot_matrix, read_external
from src.inference import LightClassifier, model_location
from src.light_state import LightState, apply_intent, reset_light
from src.train_model import compute_metrics

ON, OFF, DIM, UP = TARGET_INTENTS


class FakeModel(torch.nn.Module):
    def __init__(self, labels=None):
        super().__init__()
        self.config = SimpleNamespace(id2label=labels or dict(enumerate(TARGET_INTENTS)))

    def forward(self, **inputs):
        return SimpleNamespace(logits=torch.tensor([[1.0, 2.0, 3.0, 4.0]]).repeat(len(inputs["input_ids"]), 1))


def fake_tokenizer(texts, **kwargs):
    assert kwargs["max_length"] == 64
    assert kwargs["truncation"] and kwargs["padding"] == "max_length"
    return {"input_ids": torch.ones((len(texts), 64), dtype=torch.long)}


def test_inference_probabilities_and_mapping():
    model = FakeModel()
    classifier = LightClassifier(model, fake_tokenizer)
    prediction = classifier.predict("  Işığı   artır  ")
    assert not model.training
    assert prediction.intent == UP
    assert set(prediction.probabilities) == set(TARGET_INTENTS)
    assert sum(prediction.probabilities.values()) == pytest.approx(1)
    assert prediction.confidence == prediction.probabilities[UP]


def test_inference_rejects_empty_and_invalid_mapping():
    classifier = LightClassifier(FakeModel(), fake_tokenizer)
    with pytest.raises(ValueError, match="whitespace"):
        classifier.predict(" \n ")
    with pytest.raises(ValueError, match="four supported"):
        LightClassifier(FakeModel({0: "wrong"}), fake_tokenizer)


def test_model_location_rejects_missing_and_partial_checkpoints(tmp_path):
    local, manifest = tmp_path / "model", tmp_path / "manifest.json"
    with pytest.raises(RuntimeError, match="No local"):
        model_location(local, manifest)
    local.mkdir()
    with pytest.raises(RuntimeError, match="incomplete"):
        model_location(local, manifest)


def test_light_on_off_reset_preserves_brightness():
    state = reset_light()
    assert state == LightState(False, 60)
    state, _ = apply_intent(state, ON)
    assert state == LightState(True, 60)
    state, _ = apply_intent(state, UP)
    state, _ = apply_intent(state, OFF)
    assert state == LightState(False, 80)
    state, _ = apply_intent(state, ON)
    assert state == LightState(True, 80)
    assert reset_light() == LightState(False, 60)


def test_brightness_steps_limits_and_off_behavior():
    state, _ = apply_intent(LightState(True, 60), DIM)
    assert state.brightness == 40
    assert apply_intent(LightState(True, 20), DIM)[0].brightness == 10
    assert apply_intent(LightState(True, 90), UP)[0].brightness == 100
    for intent in (DIM, UP):
        state, message = apply_intent(LightState(False, 60), intent)
        assert state == LightState(False, 60)
        assert "off" in message
    with pytest.raises(ValueError):
        apply_intent(state, "unsupported")


def write_external(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("example_id", "intent", "utt", "source", "review_status"))
        writer.writeheader()
        writer.writerows(rows)


def test_external_freeze_rejects_unreviewed_and_detects_changes(tmp_path):
    path, manifest = tmp_path / "data.csv", tmp_path / "frozen.json"
    row = {"example_id": "1", "intent": ON, "utt": "Işığı aç", "source": "independent_collection",
           "review_status": "needs_human_review"}
    write_external(path, [row])
    with pytest.raises(ValueError, match="human_verified"):
        read_external(path, "independent")
    row["review_status"] = "human_verified"
    write_external(path, [row])
    freeze_external(path, manifest, "independent", "Test fixture collection method")
    assert load_frozen_external(path, manifest)[0][0]["intent"] == ON
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after freezing"):
        load_frozen_external(path, manifest)


def test_external_rejects_duplicate_text_and_wrong_source(tmp_path):
    path = tmp_path / "data.csv"
    row = {"example_id": "1", "intent": ON, "utt": "Işığı aç", "source": "llm_generated_draft",
           "review_status": "human_verified"}
    write_external(path, [row, {**row, "example_id": "2", "utt": " Işığı  aç "}])
    with pytest.raises(ValueError, match="Duplicate"):
        read_external(path, "synthetic")
    with pytest.raises(ValueError, match="source="):
        read_external(path, "independent")


def test_metrics_use_all_four_classes():
    result = compute_metrics([0, 1, 2, 3], [0, 1, 3, 3])
    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"][2][3] == 1
    assert len(result["per_class"]) == 4


def test_confusion_matrix_plot_accepts_json_lists(tmp_path):
    metrics = compute_metrics([0, 1, 2, 3], [0, 1, 2, 3])
    path = tmp_path / "matrix.png"
    plot_matrix(metrics, path)
    assert path.is_file()


def test_publish_and_download_verify_checkpoint_hashes(tmp_path, monkeypatch):
    import huggingface_hub
    import src.download_model as downloader
    import src.publish_model as publisher
    from src.inference import MODEL_FILES

    local = tmp_path / "checkpoint"
    local.mkdir()
    for name in MODEL_FILES:
        (local / name).write_bytes(("fixture " + name).encode())
    card = tmp_path / "card.md"
    card.write_text("Fixture card", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    calls = []

    class FakeApi:
        def whoami(self):
            return {"name": "fixture-owner"}

        def create_repo(self, **kwargs):
            calls.append(kwargs)

        def create_commit(self, **kwargs):
            return SimpleNamespace(oid="a" * 40)

    monkeypatch.setattr(publisher, "LOCAL_MODEL", local)
    monkeypatch.setattr(publisher, "CARD", card)
    monkeypatch.setattr(publisher, "HUB_MANIFEST", manifest)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "fixture-token")
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, **kwargs: str(local / name))
    publisher.publish()
    assert calls[0]["private"] is False
    assert json.loads(manifest.read_text(encoding="utf-8"))["revision"] == "a" * 40
    target = tmp_path / "downloaded"
    downloader.download_model(manifest, target)
    assert all((target / name).read_bytes() == (local / name).read_bytes() for name in MODEL_FILES)
    with pytest.raises(FileExistsError):
        downloader.download_model(manifest, target)
