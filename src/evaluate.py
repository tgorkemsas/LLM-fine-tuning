"""Evaluate the saved checkpoint on MASSIVE or a frozen, human-reviewed external set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.data_preparation import ROOT, TARGET_INTENTS, normalize_utterance
from src.inference import LightClassifier
from src.train_model import LABEL2ID, _evaluate_baseline, _write_csv, _write_json, compute_metrics, ensure_prepared_data, load_split

EXTERNAL_FIELDS = {"example_id", "intent", "utt", "source", "review_status"}
SOURCES = {
    "independent": "independent_collection",
    "synthetic": "llm_generated_draft",
    "user_guided": "user_guided_ai_assisted",
}
EXTERNAL_PREFIXES = {
    "independent": "external_test",
    "synthetic": "external_synthetic_test",
    "user_guided": "external_user_guided_test",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_external(path: Path, kind: str) -> list[dict[str, str]]:
    """Accept only explicitly reviewed records and reject duplicate IDs or text."""
    if kind not in SOURCES:
        raise ValueError(f"Unknown external dataset kind {kind!r}.")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        id_column = "example_id"
        if kind in {"synthetic", "user_guided"} and id_column not in columns and "candidate_id" in columns:
            id_column = "candidate_id"
        required = (EXTERNAL_FIELDS - {"example_id"}) | {id_column}
        if not required <= columns:
            raise ValueError(f"External CSV requires columns {sorted(EXTERNAL_FIELDS)}.")
        rows = []
        ids, texts = set(), set()
        for line, row in enumerate(reader, 2):
            example_id = (row[id_column] or "").strip()
            text = normalize_utterance(row["utt"])
            if not example_id or not text or row["intent"] not in LABEL2ID:
                raise ValueError(f"Invalid ID, utterance or intent at line {line}.")
            if row["source"] != SOURCES[kind] or row["review_status"] != "human_verified":
                raise ValueError(f"Line {line} must have source={SOURCES[kind]} and review_status=human_verified.")
            if example_id in ids or text in texts:
                raise ValueError(f"Duplicate ID or normalized utterance at line {line}.")
            ids.add(example_id)
            texts.add(text)
            rows.append({"example_id": example_id, "intent": row["intent"], "utt": text})
    if not rows:
        raise ValueError("External CSV has no reviewed examples.")
    return rows


def freeze_external(path: Path, manifest: Path, kind: str, collection_note: str) -> dict:
    """Record the reviewed file hash before any prediction is made."""
    if not collection_note.strip():
        raise ValueError("Describe the actual collection and labeling method.")
    if manifest.exists():
        raise FileExistsError(f"Manifest already exists at {manifest}. Preserve the original evaluation set.")
    rows = read_external(path, kind)
    counts = Counter(row["intent"] for row in rows)
    info = {
        "kind": kind, "sha256": file_sha256(path), "rows": len(rows),
        "class_counts": {label: counts[label] for label in TARGET_INTENTS},
        "collection_note": collection_note.strip(),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return info


def load_frozen_external(path: Path, manifest: Path) -> tuple[list[dict[str, str]], dict]:
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if file_sha256(path) != info.get("sha256"):
        raise ValueError("External CSV changed after freezing. Restore the original file before evaluation.")
    rows = read_external(path, info["kind"])
    if len(rows) != info["rows"]:
        raise ValueError("External manifest row count does not match.")
    return rows, info


def plot_matrix(metrics: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]), display_labels=TARGET_INTENTS).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=35
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_records(rows: list[dict], prefix: str, output_dir: Path, metadata: dict) -> dict:
    """Evaluate once using the saved model and a baseline fitted only on CP2 train."""
    ensure_prepared_data()
    train = load_split("train")
    classifier = LightClassifier.load()
    predictions = []
    for start in range(0, len(rows), 8):
        predictions.extend(classifier.predict_many([row["utt"] for row in rows[start:start + 8]]))
    truth = [LABEL2ID[row["intent"]] for row in rows]
    predicted = [LABEL2ID[pred.intent] for pred in predictions]
    metrics = compute_metrics(truth, predicted)
    baseline, baseline_predictions = _evaluate_baseline(
        train, [{"utt": row["utt"], "label_id": label} for row, label in zip(rows, truth)]
    )
    reference = json.loads((ROOT / "results" / "training_metrics.json").read_text(encoding="utf-8"))["test_metrics"]
    result = {"dataset": metadata, "model_metrics": metrics, "baseline_metrics": baseline,
              "cp3_official_test_metrics": reference}
    write_baseline_artifacts = prefix in {"external_synthetic_test", "external_user_guided_test"}
    if write_baseline_artifacts:
        result["device"] = next(classifier.model.parameters()).device.type
        result["cp3_official_baseline_metrics"] = json.loads(
            (ROOT / "results" / "baseline_metrics.json").read_text(encoding="utf-8")
        )["test_metrics"]
    output_dir.mkdir(parents=True, exist_ok=True)
    report_prefix = "external" if prefix == "external_test" else prefix
    _write_json(output_dir / f"{prefix}_metrics.json", result)
    _write_csv(output_dir / f"{report_prefix}_classification_report.csv",
               ("intent", "precision", "recall", "f1_score", "support"), metrics["per_class"])
    records = [{"example_id": row.get("example_id", row.get("source_id")), "utt": row["utt"],
                "intent": row["intent"], "predicted_intent": pred.intent,
                "confidence": pred.confidence, "correct": pred.intent == row["intent"]}
               for row, pred in zip(rows, predictions)]
    fields = ("example_id", "utt", "intent", "predicted_intent", "confidence", "correct")
    _write_csv(output_dir / f"{prefix}_predictions.csv", fields, records)
    _write_csv(output_dir / f"{report_prefix}_misclassified_examples.csv", fields, [r for r in records if not r["correct"]])
    plot_matrix(metrics, output_dir / f"{report_prefix}_confusion_matrix.png")
    if write_baseline_artifacts:
        baseline_prefix = f"{prefix}_baseline"
        baseline_fields = ("example_id", "utt", "intent", "predicted_intent", "correct")
        baseline_rows = []
        for row, prediction in zip(rows, baseline_predictions):
            predicted_intent = TARGET_INTENTS[prediction]
            baseline_rows.append({
                "example_id": row["example_id"], "utt": row["utt"], "intent": row["intent"],
                "predicted_intent": predicted_intent, "correct": predicted_intent == row["intent"],
            })
        _write_csv(output_dir / f"{baseline_prefix}_predictions.csv", baseline_fields, baseline_rows)
        _write_csv(output_dir / f"{baseline_prefix}_misclassified_examples.csv", baseline_fields,
                   [row for row in baseline_rows if not row["correct"]])
        _write_csv(output_dir / f"{baseline_prefix}_classification_report.csv",
                   ("intent", "precision", "recall", "f1_score", "support"), baseline["per_class"])
        plot_matrix(baseline, output_dir / f"{baseline_prefix}_confusion_matrix.png")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    official = sub.add_parser("official")
    official.add_argument("--output-dir", type=Path, default=ROOT / "results")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--csv", type=Path, required=True)
    freeze.add_argument("--manifest", type=Path, required=True)
    freeze.add_argument("--kind", choices=SOURCES, required=True)
    freeze.add_argument("--collection-note", required=True)
    external = sub.add_parser("external")
    external.add_argument("--csv", type=Path, required=True)
    external.add_argument("--manifest", type=Path, required=True)
    external.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            print(json.dumps(freeze_external(args.csv, args.manifest, args.kind, args.collection_note), ensure_ascii=False, indent=2))
            return
        if args.command == "official":
            ensure_prepared_data()
            rows = load_split("test")
            prefix, metadata = "official_evaluation", {"kind": "massive_official_test", "rows": len(rows)}
        else:
            rows, metadata = load_frozen_external(args.csv, args.manifest)
            ensure_prepared_data()
            existing = {normalize_utterance(r["utt"]) for split in ("train", "validation", "test") for r in load_split(split)}
            if any(row["utt"] in existing for row in rows):
                raise ValueError("External data contains an exact normalized MASSIVE overlap. Review provenance before evaluation.")
            prefix = EXTERNAL_PREFIXES[metadata["kind"]]
        result = evaluate_records(rows, prefix, args.output_dir, metadata)
        print(json.dumps({k: result["model_metrics"][k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
