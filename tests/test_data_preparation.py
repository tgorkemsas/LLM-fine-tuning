import csv
from collections import Counter
from pathlib import Path

from src.data_preparation import (
    SPLITS,
    TARGET_INTENTS,
    class_names_from_schema,
    find_split_leakage,
    normalize_utterance,
    prepare_rows,
    resolve_label,
    select_sample,
)


class FakeSchema:
    metadata = {
        b"huggingface": (
            b'{"info":{"features":{"intent":{"_type":"ClassLabel",'
            b'"names":["alarm_set","iot_hue_lighton"]}}}}'
        )
    }


def _rows(train=(), validation=(), test=()):
    return {"train": list(train), "validation": list(validation), "test": list(test)}


def _record(intent, text, split, source_index):
    return {
        "intent": intent,
        "raw_utt": text,
        "split": split,
        "source_index": source_index,
        "source_id": str(source_index),
    }


def test_normalization_preserves_turkish_case_punctuation_and_letters():
    assert normalize_utterance("  IŞIĞI\t  Aç!  ") == "IŞIĞI Aç!"
    assert normalize_utterance("I\u0307şığı kapat.") == "İşığı kapat."
    assert normalize_utterance(None) is None


def test_classlabel_integer_ids_resolve_using_schema_names():
    names = class_names_from_schema(FakeSchema())
    assert names == ["alarm_set", "iot_hue_lighton"]
    assert resolve_label(1, names) == "iot_hue_lighton"
    assert resolve_label("iot_hue_lightoff", names) == "iot_hue_lightoff"


def test_duplicate_text_within_split_keeps_first_occurrence():
    source = _rows(train=[
        _record("iot_hue_lighton", " Işığı aç ", "train", 0),
        _record("iot_hue_lighton", "Işığı   aç", "train", 1),
    ])
    prepared, stats = prepare_rows(source)
    assert [row["source_id"] for row in prepared["train"]] == ["0"]
    assert stats["duplicate_analysis"]["same_split_duplicate_records_removed"] == 1


def test_conflicting_labels_remove_every_record_for_ambiguous_text():
    source = _rows(
        train=[_record("iot_hue_lighton", "Işığı aç", "train", 0)],
        validation=[_record("iot_hue_lightoff", "Işığı aç", "validation", 1)],
    )
    prepared, stats = prepare_rows(source)
    assert all(not rows for rows in prepared.values())
    assert stats["duplicate_analysis"]["conflicting_label_groups"] == 1
    assert stats["duplicate_analysis"]["conflicting_label_records_removed"] == 2


def test_cross_split_duplicate_is_kept_in_highest_priority_split():
    source = _rows(
        train=[_record("iot_hue_lightup", "Biraz daha parlak", "train", 0)],
        validation=[_record("iot_hue_lightup", "Biraz daha parlak", "validation", 1)],
        test=[_record("iot_hue_lightup", "Biraz daha parlak", "test", 2)],
    )
    prepared, stats = prepare_rows(source)
    assert [len(prepared[split]) for split in SPLITS] == [1, 0, 0]
    assert stats["duplicate_analysis"]["cross_split_duplicate_records_removed"] == 2
    assert find_split_leakage(prepared) == {}


def test_leakage_detector_finds_shared_normalized_text_between_splits():
    leaking = {
        "train": [{"utt": "Işığı aç"}],
        "validation": [{"utt": "Işığı aç"}],
        "test": [],
    }
    assert find_split_leakage(leaking) == {"train__validation": ["Işığı aç"]}


def test_sample_selection_is_seeded_and_balanced():
    train = [
        {
            "source_id": f"{label}-{index}",
            "source_index": index,
            "intent": label,
            "utt": f"örnek {label} {index}",
        }
        for label in ("iot_hue_lighton", "iot_hue_lightoff", "iot_hue_lightdim", "iot_hue_lightup")
        for index in range(10)
    ]
    prepared = {"train": train}
    first = select_sample(prepared)
    second = select_sample(prepared)
    assert [row["source_id"] for row in first] == [row["source_id"] for row in second]
    assert len(first) == 20
    assert all(sum(row["intent"] == label for row in first) == 5 for label in {r["intent"] for r in train})
    assert {row["source_id"] for row in first if row["intent"] == "iot_hue_lighton"} != {
        f"iot_hue_lighton-{index}" for index in range(5)
    }


def test_external_candidates_are_balanced_unique_and_marked_for_review():
    path = Path(__file__).resolve().parents[1] / "data" / "external_test" / "natural_turkish_candidates.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        candidates = list(csv.DictReader(handle))
    assert len(candidates) == 80
    assert Counter(row["intent"] for row in candidates) == {label: 20 for label in TARGET_INTENTS}
    assert all(row["source"] == "llm_generated_draft" for row in candidates)
    assert all(row["review_status"] == "needs_human_review" for row in candidates)
    normalized = [normalize_utterance(row["utt"]) for row in candidates]
    assert len(set(normalized)) == 80
