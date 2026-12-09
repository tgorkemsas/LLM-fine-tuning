import csv

import pytest
import torch

from src.data_preparation import TARGET_INTENTS
from src.train_model import (
    LABEL2ID,
    calculate_class_weights,
    compute_metrics,
    configure_four_class_head,
    load_split,
    make_dataset,
    validate_no_split_leakage,
)


def test_label_mapping_is_stable_and_has_four_intents():
    assert LABEL2ID == {label: index for index, label in enumerate(TARGET_INTENTS)}
    assert len(LABEL2ID) == 4


def test_class_weights_use_only_train_counts_and_balance_mean():
    counts = [17, 116, 60, 72]
    labels = [index for index, count in enumerate(counts) for _ in range(count)]
    weights = calculate_class_weights(labels)
    assert len(weights) == 4
    assert sum(count * weight for count, weight in zip(counts, weights)) / len(labels) == pytest.approx(1.0)
    assert weights[0] > weights[1]
    assert [count * weight for count, weight in zip(counts, weights)] == pytest.approx([len(labels) / 4] * 4)


def test_class_weights_reject_missing_train_class():
    with pytest.raises(ValueError, match="Every target class must occur in train"):
        calculate_class_weights([0, 0, 1, 1])


def test_load_split_checks_columns_labels_and_preserves_turkish_text(tmp_path):
    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)
    path = data_dir / "train.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source_id", "split", "intent", "utt"))
        writer.writeheader()
        writer.writerow({"source_id": "1", "split": "train", "intent": "iot_hue_lighton", "utt": "Işığı aç"})
    rows = load_split("train", tmp_path)
    assert rows[0]["utt"] == "Işığı aç"
    assert rows[0]["label_id"] == LABEL2ID["iot_hue_lighton"]


def test_tokenization_uses_fixed_padding_and_keeps_labels():
    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            assert texts == ["Işığı aç"]
            assert kwargs["max_length"] == 64
            assert kwargs["truncation"] is True
            assert kwargs["padding"] == "max_length"
            return {
                "input_ids": torch.ones((1, 64), dtype=torch.long),
                "attention_mask": torch.ones((1, 64), dtype=torch.long),
            }

    dataset = make_dataset(
        FakeTokenizer(),
        [{"utt": "Işığı aç", "label_id": LABEL2ID["iot_hue_lighton"]}],
        max_length=64,
    )
    assert dataset[0]["input_ids"].shape == (64,)
    assert dataset[0]["labels"].item() == LABEL2ID["iot_hue_lighton"]


def test_four_class_model_config_produces_four_logits():
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    config = DistilBertConfig(
        vocab_size=64,
        max_position_embeddings=16,
        n_layers=1,
        dim=32,
        hidden_dim=64,
        n_heads=4,
    )
    configure_four_class_head(config)
    model = DistilBertForSequenceClassification(config)
    logits = model(input_ids=torch.randint(0, 64, (2, 8)), attention_mask=torch.ones((2, 8), dtype=torch.long)).logits
    assert logits.shape == (2, 4)
    assert model.config.label2id == LABEL2ID


def test_metrics_include_macro_per_class_and_confusion_matrix():
    metrics = compute_metrics([0, 0, 1, 1, 2, 3], [0, 1, 1, 1, 2, 0])
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert len(metrics["per_class"]) == 4
    assert metrics["confusion_matrix"] == [
        [1, 1, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
    ]


def test_split_leakage_guard_accepts_disjoint_text_and_rejects_shared_text():
    train = [{"utt": "Işığı aç"}]
    validation = [{"utt": "Pencereyi kapat"}]
    test = [{"utt": "Lambayı kıs"}]
    validate_no_split_leakage(train, validation, test)

    with pytest.raises(ValueError, match="Data leakage detected"):
        validate_no_split_leakage(train, [{"utt": " Işığı   aç "}], test)
