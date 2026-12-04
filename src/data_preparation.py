"""Download and prepare the Turkish MASSIVE 1.1 light-intent subset.

The source is pinned to an immutable Hugging Face repository revision.  Only
the three official partitions are used; duplicates are resolved without
moving examples between those partitions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "AmazonScience/massive"
DATASET_CONFIG = "all_1.1"
DATASET_REVISION = "bdbbb020e3ac75ee686f5187495995efb8d5a3b4"
LOCALE = "tr-TR"
LICENSE = "CC BY 4.0"
SPLITS = ("train", "validation", "test")
TARGET_INTENTS = (
    "iot_hue_lighton",
    "iot_hue_lightoff",
    "iot_hue_lightdim",
    "iot_hue_lightup",
)
SAMPLE_SEED = 425
SAMPLE_PER_CLASS = 5
SPLIT_PRIORITY = {name: index for index, name in enumerate(SPLITS)}
RAW_DIR = ROOT / "data" / "raw" / "massive_1.1"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
SAMPLE_PATH = ROOT / "data" / "sample" / "processed_sample.csv"

PARQUET_PATHS = {
    "train": "all_1.1/massive-train.parquet",
    "validation": "all_1.1/massive-validation.parquet",
    "test": "all_1.1/massive-test.parquet",
}


def normalize_utterance(text: str | None) -> str | None:
    """Apply conservative, case-preserving Unicode and whitespace cleanup."""
    if text is None:
        return None
    if not isinstance(text, str):
        raise TypeError(f"Utterance must be text or None, got {type(text).__name__}")
    # NFC composes canonically equivalent characters without transliteration.
    return " ".join(unicodedata.normalize("NFC", text).split())


def _find_class_names(value: Any, feature_name: str) -> list[str] | None:
    """Find Hugging Face ClassLabel names in Parquet schema metadata."""
    if isinstance(value, dict):
        if value.get("_type") == "ClassLabel" and isinstance(value.get("names"), list):
            if all(isinstance(name, str) for name in value["names"]):
                return value["names"]
        # The standard HF metadata shape nests each feature under `features`.
        features = value.get("features")
        if isinstance(features, dict) and feature_name in features:
            found = _find_class_names(features[feature_name], feature_name)
            if found:
                return found
        for nested in value.values():
            found = _find_class_names(nested, feature_name)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_class_names(nested, feature_name)
            if found:
                return found
    return None


def class_names_from_schema(schema: Any, feature_name: str = "intent") -> list[str] | None:
    """Read a ClassLabel mapping from Arrow/Hugging Face schema metadata."""
    for key, payload in (schema.metadata or {}).items():
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            continue
        names = _find_class_names(decoded, feature_name)
        if names:
            return names
    return None


def resolve_label(value: Any, class_names: Sequence[str] | None) -> str | None:
    """Resolve string labels and integer ClassLabel IDs consistently."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    # bool is an int subclass but can never be a valid intent class ID.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Unsupported intent value {value!r} ({type(value).__name__})")
    if class_names is None:
        raise ValueError(
            "The Parquet intent column contains integer ClassLabel IDs, but its "
            "schema has no ClassLabel names metadata. Refusing to guess the mapping."
        )
    if value < 0 or value >= len(class_names):
        raise ValueError(f"Intent ClassLabel ID {value} is outside the schema mapping")
    return class_names[value]


def _download_one(split: str, relative_path: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
        f"{DATASET_REVISION}/{relative_path}"
    )
    temp_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CIF425-CP2/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temp_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temp_path.stat().st_size == 0:
            raise OSError("server returned an empty file")
        temp_path.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download official {split} data from {url}. Check network access "
            "and retry; no alternate dataset was substituted."
        ) from exc


def download_source(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Download the pinned official Parquet files, preserving source files."""
    files: dict[str, Path] = {}
    for split, relative_path in PARQUET_PATHS.items():
        destination = raw_dir / Path(relative_path).name
        _download_one(split, relative_path, destination)
        files[split] = destination
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source_partitions(
    files: Mapping[str, Path],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], dict[str, Any]]:
    """Read Turkish source rows from the official all_1.1 Parquet partitions."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "PyArrow is required to read the official Parquet files. Install the "
            "pinned project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    rows_by_split: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    source_row_counts: dict[str, int] = {}
    schema_details: dict[str, Any] = {}
    for split in SPLITS:
        path = files[split]
        try:
            table = pq.read_table(path, columns=["id", "locale", "intent", "utt"])
        except Exception as exc:  # provide a useful schema/file error for CLI users
            raise RuntimeError(f"Could not read {split} Parquet file {path}: {exc}") from exc
        source_row_counts[split] = table.num_rows
        required_columns = {"locale", "intent", "utt"}
        absent = required_columns - set(table.column_names)
        if absent:
            raise ValueError(
                f"Invalid MASSIVE schema in {path}: missing columns {sorted(absent)}; "
                f"found {table.column_names}."
            )
        names = class_names_from_schema(table.schema, "intent")
        schema_details[split] = {
            "required_field_types": {
                name: str(table.schema.field(name).type)
                for name in ("id", "locale", "intent", "utt")
                if name in table.column_names
            },
            "intent_classlabel_count": len(names) if names is not None else None,
            "target_intent_class_ids": (
                {label: names.index(label) for label in TARGET_INTENTS if label in names}
                if names is not None else {}
            ),
        }
        columns = table.to_pylist()
        for source_index, row in enumerate(columns):
            if row.get("locale") != LOCALE:
                continue
            label = resolve_label(row.get("intent"), names)
            rows_by_split[split].append(
                {
                    "source_id": row.get("id"),
                    "source_index": source_index,
                    "intent": label,
                    "raw_utt": row.get("utt"),
                    "split": split,
                }
            )
    missing_splits = [split for split, rows in rows_by_split.items() if not rows]
    if missing_splits:
        raise ValueError(
            f"No {LOCALE} records were found in official partitions {missing_splits}; "
            "check the dataset configuration and source revision."
        )
    return rows_by_split, source_row_counts, schema_details


def prepare_rows(
    source_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Filter, normalize, remove label conflicts, and de-duplicate rows."""
    if set(source_rows) != set(SPLITS):
        raise ValueError(f"Expected exactly these splits: {SPLITS}")

    selected: list[dict[str, Any]] = []
    per_split: dict[str, dict[str, int]] = {}
    normalization_examples: list[dict[str, Any]] = []
    for split in SPLITS:
        counts = Counter({
            "source_turkish_rows": len(source_rows[split]),
            "missing_label_removed": 0,
            "out_of_scope_intent_removed": 0,
            "target_intent_rows": 0,
            "missing_utterance_removed": 0,
            "empty_utterance_removed": 0,
            "normalization_changed": 0,
            "usable_target_rows_before_deduplication": 0,
        })
        for source in source_rows[split]:
            label = source.get("intent")
            if label is None:
                counts["missing_label_removed"] += 1
                continue
            if label not in TARGET_INTENTS:
                counts["out_of_scope_intent_removed"] += 1
                continue
            counts["target_intent_rows"] += 1
            raw_utt = source.get("raw_utt", source.get("utt"))
            if raw_utt is None:
                counts["missing_utterance_removed"] += 1
                continue
            normalized = normalize_utterance(raw_utt)
            if not normalized:
                counts["empty_utterance_removed"] += 1
                continue
            if normalized != raw_utt:
                counts["normalization_changed"] += 1
            record = {
                "source_id": source.get("source_id"),
                "source_index": source.get("source_index", len(selected)),
                "split": split,
                "intent": label,
                "utt": normalized,
                "raw_utt": raw_utt,
            }
            selected.append(record)
            counts["usable_target_rows_before_deduplication"] += 1
            if raw_utt != normalized and len(normalization_examples) < 5:
                normalization_examples.append(
                    {"split": split, "before": raw_utt, "after": normalized, "changed": True}
                )
        per_split[split] = dict(counts)

    # Include real unchanged examples if the source already follows the rules.
    if not normalization_examples:
        normalization_examples = [
            {"split": row["split"], "before": row["raw_utt"], "after": row["utt"], "changed": False}
            for row in selected[:5]
        ]

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_text_groups: dict[tuple[str, str], int] = Counter()
    for row in selected:
        groups[row["utt"]].append(row)
        split_text_groups[(row["split"], row["utt"])] += 1

    conflict_texts = {
        text for text, group in groups.items() if len({row["intent"] for row in group}) > 1
    }
    conflicting_records_removed = sum(len(groups[text]) for text in conflict_texts)
    non_conflicting = [row for row in selected if row["utt"] not in conflict_texts]
    for text in conflict_texts:
        for row in groups[text]:
            per_split[row["split"]]["conflicting_label_records_removed"] = (
                per_split[row["split"]].get("conflicting_label_records_removed", 0) + 1
            )

    seen: dict[str, str] = {}
    retained: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    same_split_removed = 0
    cross_split_removed = 0
    for row in non_conflicting:
        text = row["utt"]
        previous_split = seen.get(text)
        if previous_split is None:
            seen[text] = row["split"]
            retained[row["split"]].append(row)
        elif previous_split == row["split"]:
            same_split_removed += 1
            per_split[row["split"]]["same_split_duplicate_records_removed"] = (
                per_split[row["split"]].get("same_split_duplicate_records_removed", 0) + 1
            )
        else:
            cross_split_removed += 1
            per_split[row["split"]]["cross_split_duplicate_records_removed"] = (
                per_split[row["split"]].get("cross_split_duplicate_records_removed", 0) + 1
            )

    for split in SPLITS:
        for key in (
            "conflicting_label_records_removed",
            "same_split_duplicate_records_removed",
            "cross_split_duplicate_records_removed",
        ):
            per_split[split][key] = per_split[split].get(key, 0)
        per_split[split]["final_records"] = len(retained[split])

    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    cross_split_duplicate_groups = sum(len({row["split"] for row in group}) > 1 for group in duplicate_groups)
    same_split_duplicate_occurrences = sum(
        max(0, occurrences - 1) for occurrences in split_text_groups.values()
    )
    stats = {
        "per_split": per_split,
        "duplicate_analysis": {
            "normalized_duplicate_groups_before_resolution": len(duplicate_groups),
            "duplicate_records_beyond_first_before_resolution": sum(len(group) - 1 for group in duplicate_groups),
            "same_split_duplicate_occurrences_detected": same_split_duplicate_occurrences,
            "cross_split_duplicate_groups_detected": cross_split_duplicate_groups,
            "conflicting_label_groups": len(conflict_texts),
            "conflicting_label_records_removed": conflicting_records_removed,
            "same_split_duplicate_records_removed": same_split_removed,
            "cross_split_duplicate_records_removed": cross_split_removed,
            "total_records_removed_for_conflicts_or_duplicates": (
                conflicting_records_removed + same_split_removed + cross_split_removed
            ),
        },
        "normalization_examples": normalization_examples,
    }
    return retained, stats


def find_split_leakage(records_by_split: Mapping[str, Iterable[Mapping[str, Any]]]) -> dict[str, list[str]]:
    """Return normalized utterances shared by any pair of splits."""
    normalized_sets = {
        split: {record["utt"] for record in rows}
        for split, rows in records_by_split.items()
    }
    leakage: dict[str, list[str]] = {}
    names = list(normalized_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = normalized_sets[left] & normalized_sets[right]
            if overlap:
                leakage[f"{left}__{right}"] = sorted(overlap)
    return leakage


def select_sample(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    per_class: int = SAMPLE_PER_CLASS,
    seed: int = SAMPLE_SEED,
) -> list[Mapping[str, Any]]:
    """Choose a reproducible, varied sample from prepared training records."""
    rng = random.Random(seed)
    selected: list[Mapping[str, Any]] = []
    train_rows = records_by_split["train"]
    for label in TARGET_INTENTS:
        candidates = [row for row in train_rows if row["intent"] == label]
        selected_for_class = rng.sample(candidates, k=min(per_class, len(candidates)))
        # Randomize membership but keep stable source order in the CSV.
        selected.extend(sorted(selected_for_class, key=lambda row: row.get("source_index", 0)))
    return selected


def _length_metrics(values: Sequence[str | int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None}
    # Pass either texts (character length) or precomputed integer word counts.
    lengths = [value if isinstance(value, int) else len(value) for value in values]
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(statistics.fmean(lengths), 4),
        "median": statistics.median(lengths),
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _class_counts(records_by_split: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for split in SPLITS:
        rows = records_by_split[split]
        counts = Counter(row["intent"] for row in rows)
        total = len(rows)
        for label in TARGET_INTENTS:
            count = counts.get(label, 0)
            output.append(
                {
                    "split": split,
                    "intent": label,
                    "count": count,
                    "percentage": round((count / total * 100), 4) if total else 0.0,
                }
            )
    return output


def _length_rows(records_by_split: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for split in SPLITS:
        for label in TARGET_INTENTS:
            texts = [row["utt"] for row in records_by_split[split] if row["intent"] == label]
            chars = [len(text) for text in texts]
            words = [len(text.split()) for text in texts]
            output.append(
                {
                    "split": split,
                    "intent": label,
                    "count": len(texts),
                    "character_min": min(chars) if chars else "",
                    "character_max": max(chars) if chars else "",
                    "character_mean": round(statistics.fmean(chars), 4) if chars else "",
                    "character_median": statistics.median(chars) if chars else "",
                    "word_min": min(words) if words else "",
                    "word_max": max(words) if words else "",
                    "word_mean": round(statistics.fmean(words), 4) if words else "",
                    "word_median": statistics.median(words) if words else "",
                }
            )
    return output


def _make_plots(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    class_counts: Sequence[Mapping[str, Any]],
) -> None:
    # The desktop home directory may be read-only in sandboxed/reproducible runs.
    mpl_config_dir = Path(tempfile.gettempdir()) / "cif425-matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required to write the CP2 figures. Install the pinned "
            "project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    width = 0.22
    x = list(range(len(TARGET_INTENTS)))
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for split_index, split in enumerate(SPLITS):
        values = [
            next(row["count"] for row in class_counts if row["split"] == split and row["intent"] == label)
            for label in TARGET_INTENTS
        ]
        positions = [value + (split_index - 1) * width for value in x]
        axis.bar(positions, values, width=width, label=split)
    axis.set_xticks(x, TARGET_INTENTS, rotation=15, ha="right")
    axis.set_ylabel("Prepared examples")
    axis.set_title("Turkish MASSIVE target intent counts by official split")
    axis.legend(title="Official split")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "class_distribution.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for split in SPLITS:
        texts = [row["utt"] for row in records_by_split[split]]
        axes[0].hist([len(text) for text in texts], bins=24, alpha=0.5, label=split)
        axes[1].hist([len(text.split()) for text in texts], bins=20, alpha=0.5, label=split)
    axes[0].set_title("Character length")
    axes[0].set_xlabel("Characters")
    axes[1].set_title("Whitespace-delimited word length")
    axes[1].set_xlabel("Words")
    for axis in axes:
        axis.set_ylabel("Prepared examples")
        axis.legend(title="Official split")
    figure.suptitle("Turkish MASSIVE target utterance lengths")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "text_length_distribution.png", dpi=160)
    plt.close(figure)


def _source_manifest(
    files: Mapping[str, Path],
    source_rows: Mapping[str, Sequence[Any]],
    source_row_counts: Mapping[str, int],
    schema_details: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "locale_filter": LOCALE,
        "license": LICENSE,
        "revision": DATASET_REVISION,
        "revision_url": f"https://huggingface.co/datasets/{DATASET_ID}/tree/{DATASET_REVISION}/{DATASET_CONFIG}",
        "parquet_paths": PARQUET_PATHS,
        "parquet_sha256": {split: sha256_file(path) for split, path in files.items()},
        "parquet_schema": dict(schema_details),
        "source_parquet_row_counts_all_locales": dict(source_row_counts),
        "source_row_counts_turkish": {split: len(rows) for split, rows in source_rows.items()},
    }


def run_pipeline(skip_download: bool = False) -> dict[str, Any]:
    """Run acquisition, cleaning, statistics, and artifact generation."""
    if skip_download:
        files = {split: RAW_DIR / Path(relative_path).name for split, relative_path in PARQUET_PATHS.items()}
        missing = [str(path) for path in files.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"--skip-download requested, but source files are missing: {missing}")
    else:
        files = download_source()
    source_rows, source_row_counts, schema_details = read_source_partitions(files)
    prepared, cleaning = prepare_rows(source_rows)
    leakage = find_split_leakage(prepared)
    if leakage:
        raise AssertionError(f"Prepared records leak across official splits: {leakage}")

    per_class_counts = _class_counts(prepared)
    length_rows = _length_rows(prepared)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        _write_csv(
            PROCESSED_DIR / f"{split}.csv",
            ("source_id", "split", "intent", "utt"),
            prepared[split],
        )
    _write_csv(
        RESULTS_DIR / "class_distribution.csv",
        ("split", "intent", "count", "percentage"),
        per_class_counts,
    )
    _write_csv(
        RESULTS_DIR / "text_length_statistics.csv",
        (
            "split", "intent", "count", "character_min", "character_max",
            "character_mean", "character_median", "word_min", "word_max",
            "word_mean", "word_median",
        ),
        length_rows,
    )
    sample_rows = select_sample(prepared)
    _write_csv(SAMPLE_PATH, ("source_id", "split", "intent", "utt"), sample_rows)

    class_counts_by_split = {
        split: {label: 0 for label in TARGET_INTENTS} for split in SPLITS
    }
    for row in per_class_counts:
        class_counts_by_split[row["split"]][row["intent"]] = row["count"]
    length_summary: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        rows = prepared[split]
        length_summary[split] = {
            "all_classes": {
                "character_length": _length_metrics([row["utt"] for row in rows]),
                "word_length": _length_metrics([len(row["utt"].split()) for row in rows]),
            },
            "by_class": {},
        }
        for label in TARGET_INTENTS:
            texts = [row["utt"] for row in rows if row["intent"] == label]
            length_summary[split]["by_class"][label] = {
                "count": len(texts),
                "character_length": _length_metrics(texts),
                "word_length": _length_metrics([len(text.split()) for text in texts]),
            }

    selected_counts = {
        split: {label: sum(row.get("intent") == label for row in source_rows[split]) for label in TARGET_INTENTS}
        for split in SPLITS
    }
    final_counts = {split: len(prepared[split]) for split in SPLITS}
    absent_classes = [
        label for label in TARGET_INTENTS
        if sum(class_counts_by_split[split][label] for split in SPLITS) == 0
    ]
    source_info = _source_manifest(files, source_rows, source_row_counts, schema_details)
    stats = {
        "dataset_source": source_info,
        "original_row_counts": {
            "all_locales_in_source_parquet": dict(source_row_counts),
            "turkish_locale": {split: len(source_rows[split]) for split in SPLITS},
        },
        "target_intents": list(TARGET_INTENTS),
        "target_intent_rows_before_cleaning": selected_counts,
        "final_record_counts": final_counts,
        "final_total_records": sum(final_counts.values()),
        "class_counts_and_percentages": per_class_counts,
        "cleaning": cleaning["per_split"],
        "duplicates_and_conflicts": cleaning["duplicate_analysis"],
        "normalization": {
            "method": "Unicode NFC; trim ends and collapse Unicode whitespace; preserve casing and punctuation",
            "lowercasing": False,
            "examples": cleaning["normalization_examples"],
        },
        "text_length_statistics": length_summary,
        "split_leakage": leakage,
        "missing_target_classes": absent_classes,
        "low_representation_threshold_examples": 30,
        "low_representation_classes": {
            label: sum(class_counts_by_split[split][label] for split in SPLITS)
            for label in TARGET_INTENTS
            if sum(class_counts_by_split[split][label] for split in SPLITS) < 30
        },
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(RAW_DIR / "source_manifest.json", source_info)
    _write_json(RESULTS_DIR / "data_statistics.json", stats)
    _make_plots(prepared, per_class_counts)
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use already downloaded official Parquet files in data/raw/massive_1.1.",
    )
    args = parser.parse_args(argv)
    try:
        stats = run_pipeline(skip_download=args.skip_download)
    except Exception as exc:
        print(f"CP2 data preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "final_record_counts": stats["final_record_counts"],
        "final_total_records": stats["final_total_records"],
        "duplicates_and_conflicts": stats["duplicates_and_conflicts"],
        "missing_target_classes": stats["missing_target_classes"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
