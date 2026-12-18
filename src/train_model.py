"""Fine-tune DistilBERTurk and evaluate it against the CP2 baseline."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Support both `python -m src.train_model` and direct `python src/train_model.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preparation import ROOT, SPLITS, TARGET_INTENTS, normalize_utterance


MODEL_ID = "dbmdz/distilbert-base-turkish-cased"
MODEL_REVISION = "8ecd4d034c2612d4c5940795b4f2552a9f3543d6"  # CP3 pretrained source
DEFAULT_OUTPUT_DIR = ROOT / "models" / "distilberturk-best"
RESULTS_DIR = ROOT / "results"
LABEL2ID = {label: index for index, label in enumerate(TARGET_INTENTS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 2e-5
    batch_size: int = 8
    max_epochs: int = 10
    max_length: int = 64
    weight_decay: float = 0.01
    seed: int = 425
    early_stopping_patience: int = 3
    num_workers: int = 0


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for repeatable runs."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_prepared_data(root: Path = ROOT) -> None:
    """Run CP2 acquisition only when one of its processed split files is absent."""
    data_dir = root / "data" / "processed"
    missing = [split for split in SPLITS if not (data_dir / f"{split}.csv").is_file()]
    if not missing:
        return
    print(f"Missing prepared split(s) {missing}; running the CP2 data pipeline.")
    script = root / "src" / "data_preparation.py"
    subprocess.run([sys.executable, str(script)], cwd=root, check=True)


def load_split(split: str, root: Path = ROOT) -> list[dict[str, Any]]:
    """Load one prepared split while preserving its exact text and official rows."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
    path = root / "data" / "processed" / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared {split} data not found at {path}.")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"source_id", "split", "intent", "utt"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        records: list[dict[str, Any]] = []
        for row_number, row in enumerate(reader, start=2):
            text = row["utt"]
            label = row["intent"]
            if row["split"] != split:
                raise ValueError(f"{path}:{row_number} has split={row['split']!r}, expected {split!r}.")
            if label not in LABEL2ID:
                raise ValueError(f"{path}:{row_number} has unsupported intent {label!r}.")
            if not text or normalize_utterance(text) != text:
                raise ValueError(f"{path}:{row_number} has empty or non-normalized utt text.")
            records.append(
                {
                    "source_id": row["source_id"],
                    "split": split,
                    "intent": label,
                    "label_id": LABEL2ID[label],
                    "utt": text,
                }
            )
    if not records:
        raise ValueError(f"Prepared {split} data at {path} is empty.")
    return records


def calculate_class_weights(train_label_ids: Sequence[int]) -> list[float]:
    """Return normalized inverse-frequency weights using training labels only.

    Each class receives N / (K * n_c), making the mean weight across training
    examples one. No validation or test labels are accepted by this function.
    """
    if not train_label_ids:
        raise ValueError("Cannot calculate class weights from an empty training label list.")
    counts = np.bincount(np.asarray(train_label_ids, dtype=np.int64), minlength=len(TARGET_INTENTS))
    if len(counts) != len(TARGET_INTENTS) or np.any(counts == 0):
        raise ValueError(f"Every target class must occur in train; observed counts: {counts.tolist()}.")
    total = int(counts.sum())
    class_count = len(TARGET_INTENTS)
    return [float(total / (class_count * int(count))) for count in counts]


def validate_no_split_leakage(
    train_records: Sequence[Mapping[str, Any]],
    validation_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Fail fast if an identical NFC/whitespace-normalized utterance crosses splits."""
    records_by_split = {
        "train": {normalize_utterance(str(row["utt"])) for row in train_records},
        "validation": {normalize_utterance(str(row["utt"])) for row in validation_records},
    }
    if test_records is not None:
        records_by_split["test"] = {normalize_utterance(str(row["utt"])) for row in test_records}
    split_names = list(records_by_split)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1 :]:
            overlap = records_by_split[first] & records_by_split[second]
            if not overlap:
                continue
            sample = sorted(overlap)[0]
            raise ValueError(
                f"Data leakage detected: {len(overlap)} normalized utterance(s) appear in "
                f"both {first} and {second}; example={sample!r}."
            )


def encode_texts(tokenizer: Any, texts: Sequence[str], max_length: int) -> Mapping[str, Any]:
    """Tokenize untouched CP2 text with fixed-length padding and truncation."""
    if not texts:
        raise ValueError("Cannot tokenize an empty text sequence.")
    return tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )


def make_dataset(tokenizer: Any, records: Sequence[Mapping[str, Any]], max_length: int) -> Any:
    """Create a small in-memory torch dataset from already prepared records."""
    import torch
    from torch.utils.data import Dataset

    encodings = encode_texts(tokenizer, [row["utt"] for row in records], max_length)

    class IntentDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> dict[str, Any]:
            item = {key: value[index] for key, value in encodings.items()}
            item["labels"] = torch.tensor(records[index]["label_id"], dtype=torch.long)
            return item

    return IntentDataset()


def resolve_model_revision(model_name: str = MODEL_ID) -> tuple[Any, str]:
    """Resolve `main` once and return its config plus immutable commit SHA."""
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    try:
        revision = HfApi().model_info(model_name, revision=MODEL_REVISION).sha
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve {MODEL_REVISION!r} for {model_name} from the Hugging Face Hub: {exc}"
        ) from exc
    if not revision or len(revision) != 40:
        raise RuntimeError(
            f"Could not resolve an immutable revision for {model_name}; refusing to load "
            "tokenizer and model from potentially different revisions."
        )
    base_config = AutoConfig.from_pretrained(model_name, revision=revision)
    return base_config, revision


def configure_four_class_head(config: Any) -> Any:
    """Set the classification head dimensions and stable label names."""
    config.num_labels = len(TARGET_INTENTS)
    config.label2id = dict(LABEL2ID)
    config.id2label = dict(ID2LABEL)
    return config


def load_model_and_tokenizer(model_name: str = MODEL_ID) -> tuple[Any, Any, str]:
    """Load the cased tokenizer and four-class model from one model revision."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config, revision = resolve_model_revision(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    configure_four_class_head(config)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        revision=revision,
        config=config,
        ignore_mismatched_sizes=True,
        use_safetensors=True,
    )
    if model.config.num_labels != len(TARGET_INTENTS):
        raise RuntimeError(f"Expected four logits, got num_labels={model.config.num_labels}.")
    return model, tokenizer, revision


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    """Compute fixed-label macro and per-class metrics in canonical label order."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(TARGET_INTENTS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = [
        {
            "intent": TARGET_INTENTS[index],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index]),
        }
        for index in labels
    ]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "label_order": list(TARGET_INTENTS),
    }


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _evaluate(
    model: Any,
    loader: Any,
    device: Any,
    criterion: Any,
    use_amp: bool,
) -> tuple[float, list[int], list[int], list[list[float]]]:
    import torch

    model.eval()
    loss_total = 0.0
    seen = 0
    truths: list[int] = []
    predictions: list[int] = []
    confidences: list[list[float]] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items() if key != "labels"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
                loss = criterion(logits, labels)
            probabilities = torch.softmax(logits.float(), dim=-1)
            count = labels.shape[0]
            loss_total += float(loss.item()) * count
            seen += count
            truths.extend(labels.cpu().tolist())
            predictions.extend(probabilities.argmax(dim=-1).cpu().tolist())
            confidences.extend(probabilities.cpu().tolist())
    return loss_total / max(seen, 1), truths, predictions, confidences


def _train_epochs(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Mapping[str, Any]],
    validation_records: Sequence[Mapping[str, Any]],
    class_weights: Sequence[float],
    config: TrainingConfig,
    output_dir: Path,
    device: Any,
) -> tuple[list[dict[str, Any]], int, dict[str, Any], float]:
    import torch
    from torch.utils.data import DataLoader

    train_dataset = make_dataset(tokenizer, train_records, config.max_length)
    validation_dataset = make_dataset(tokenizer, validation_records, config.max_length)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    best_validation: dict[str, Any] = {}
    stale_epochs = 0
    started = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_seen = 0
        for batch in train_loader:
            labels = batch["labels"].to(device)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items() if key != "labels"}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            count = labels.shape[0]
            train_loss_total += float(loss.detach().item()) * count
            train_seen += count

        validation_loss, y_true, y_pred, _ = _evaluate(
            model, validation_loader, device, criterion, use_amp
        )
        metrics = compute_metrics(y_true, y_pred)
        row = {
            "epoch": epoch,
            "training_loss": train_loss_total / max(train_seen, 1),
            "validation_loss": validation_loss,
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_precision": metrics["macro_precision"],
            "validation_macro_recall": metrics["macro_recall"],
            "validation_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}: train_loss={row['training_loss']:.4f} "
            f"val_loss={validation_loss:.4f} val_acc={metrics['accuracy']:.4f} "
            f"val_macro_f1={metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_validation = {**metrics, "loss": validation_loss}
            stale_epochs = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        else:
            stale_epochs += 1
            if stale_epochs >= config.early_stopping_patience:
                print(
                    f"Early stopping after {epoch} epochs; validation macro-F1 did not "
                    f"improve for {config.early_stopping_patience} consecutive epochs."
                )
                break
    return history, best_epoch, best_validation, time.perf_counter() - started


def _predict_records(model: Any, tokenizer: Any, records: Sequence[Mapping[str, Any]], config: TrainingConfig, device: Any) -> tuple[list[int], list[list[float]]]:
    import torch
    from torch.utils.data import DataLoader

    dataset = make_dataset(tokenizer, records, config.max_length)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    model.eval()
    predictions: list[int] = []
    probabilities_all: list[list[float]] = []
    with torch.no_grad():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs).logits
            probabilities = torch.softmax(logits.float(), dim=-1)
            predictions.extend(probabilities.argmax(dim=-1).cpu().tolist())
            probabilities_all.extend(probabilities.cpu().tolist())
    return predictions, probabilities_all


def _evaluate_baseline(
    train_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]],
    seed: int = 425,
) -> tuple[dict[str, Any], list[int]]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    baseline.fit(
        [row["utt"] for row in train_records],
        [row["label_id"] for row in train_records],
    )
    predictions = baseline.predict([row["utt"] for row in test_records]).astype(int).tolist()
    return compute_metrics([row["label_id"] for row in test_records], predictions), predictions


def _write_plots(
    history: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    results_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["training_loss"] for row in history], marker="o", label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], marker="o", label="Validation")
    axes[0].set_title("Weighted cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], marker="o", label="Accuracy")
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], marker="o", label="Macro-F1")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(results_dir / "loss_curves.png", dpi=160)
    plt.close(figure)

    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_INTENTS)
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=35)
    axis.set_title("DistilBERTurk test confusion matrix")
    figure.tight_layout()
    figure.savefig(results_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def run_experiment(
    config: TrainingConfig | None = None,
    root: Path = ROOT,
    output_dir: Path | None = None,
    model_name: str = MODEL_ID,
) -> dict[str, Any]:
    """Run training, select only by validation macro-F1, then evaluate the test set."""
    import torch
    import transformers
    import sklearn
    from transformers import AutoModelForSequenceClassification

    config = config or TrainingConfig()
    output_dir = output_dir or (root / "models" / "distilberturk-best")
    results_dir = root / "results"
    ensure_prepared_data(root)
    train_records = load_split("train", root)
    validation_records = load_split("validation", root)
    # CP2 partitions must remain fixed, while this invariant prevents accidental reuse.
    validate_no_split_leakage(train_records, validation_records)
    train_counts = {label: sum(row["intent"] == label for row in train_records) for label in TARGET_INTENTS}
    validation_counts = {label: sum(row["intent"] == label for row in validation_records) for label in TARGET_INTENTS}
    class_weights = calculate_class_weights([row["label_id"] for row in train_records])

    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats(device)
        print(f"Using CUDA GPU: {device_name} (mixed precision enabled).")
    else:
        device_name = "CPU"
        print("WARNING: CUDA GPU is unavailable; training will run on CPU and may be slow.")

    model, tokenizer, model_revision = load_model_and_tokenizer(model_name)
    model.to(device)
    history, best_epoch, best_validation, elapsed_seconds = _train_epochs(
        model,
        tokenizer,
        train_records,
        validation_records,
        class_weights,
        config,
        output_dir,
        device,
    )
    if best_epoch == 0:
        raise RuntimeError("Training did not produce a best checkpoint.")

    # Test rows are read only after validation has selected and saved the best checkpoint.
    test_records = load_split("test", root)
    validate_no_split_leakage(train_records, validation_records, test_records)
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir, local_files_only=True)
    best_model.to(device)
    predictions, probabilities = _predict_records(best_model, tokenizer, test_records, config, device)
    y_true = [row["label_id"] for row in test_records]
    test_metrics = compute_metrics(y_true, predictions)
    baseline_metrics, baseline_predictions = _evaluate_baseline(train_records, test_records, config.seed)

    history_fields = (
        "epoch", "training_loss", "validation_loss", "validation_accuracy",
        "validation_macro_precision", "validation_macro_recall", "validation_macro_f1",
    )
    _write_csv(results_dir / "training_history.csv", history_fields, history)
    _write_csv(
        results_dir / "classification_report.csv",
        ("intent", "precision", "recall", "f1_score", "support"),
        test_metrics["per_class"],
    )
    prediction_rows: list[dict[str, Any]] = []
    for row, pred, proba in zip(test_records, predictions, probabilities):
        prediction_rows.append(
            {
                "source_id": row["source_id"],
                "split": "test",
                "intent": row["intent"],
                "predicted_intent": ID2LABEL[pred],
                "confidence": float(max(proba)),
                "correct": pred == row["label_id"],
                "utt": row["utt"],
            }
        )
    prediction_fields = (
        "source_id", "split", "intent", "predicted_intent", "confidence", "correct", "utt",
    )
    _write_csv(results_dir / "test_predictions.csv", prediction_fields, prediction_rows)
    _write_csv(
        results_dir / "misclassified_examples.csv",
        prediction_fields,
        [row for row in prediction_rows if not row["correct"]],
    )

    hardware = {
        "device": device.type,
        "device_name": device_name,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
    }
    training_metrics = {
        "model_id": model_name,
        "model_revision": model_revision,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "early_stopping_patience": config.early_stopping_patience,
        "best_validation_metrics": best_validation,
        "test_metrics": test_metrics,
        "class_weights_train_only": {label: class_weights[index] for index, label in enumerate(TARGET_INTENTS)},
        "training_examples": len(train_records),
        "validation_examples": len(validation_records),
        "test_examples": len(test_records),
        "training_seconds": elapsed_seconds,
        "hardware": hardware,
    }
    _write_json(results_dir / "training_metrics.json", training_metrics)
    _write_json(
        results_dir / "baseline_metrics.json",
        {
            "method": "TfidfVectorizer(1,2-grams, sublinear_tf=True) + LogisticRegression(class_weight='balanced')",
            "training_examples": len(train_records),
            "test_examples": len(test_records),
            "test_metrics": baseline_metrics,
        },
    )
    training_config = {
        "model_id": model_name,
        "model_revision": model_revision,
        "label2id": LABEL2ID,
        "id2label": {str(index): label for index, label in ID2LABEL.items()},
        "training_parameters": asdict(config),
        "class_weight_formula": "N / (K * class_count); normalized inverse-frequency weights from train only",
        "class_counts": {"train": train_counts, "validation": validation_counts, "test": {label: sum(r['intent'] == label for r in test_records) for label in TARGET_INTENTS}},
        "class_weights_train_only": {label: class_weights[index] for index, label in enumerate(TARGET_INTENTS)},
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_seconds": elapsed_seconds,
        "hardware": hardware,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    _write_json(results_dir / "training_config.json", training_config)
    _write_plots(history, test_metrics, results_dir)
    print(
        f"Best checkpoint: epoch {best_epoch}; test accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}; baseline macro-F1={baseline_metrics['macro_f1']:.4f}."
    )
    return {"training_metrics": training_metrics, "baseline_metrics": baseline_metrics, "history": history}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=425)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    config = TrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        max_length=args.max_length,
        weight_decay=args.weight_decay,
        seed=args.seed,
        early_stopping_patience=args.patience,
    )
    try:
        run_experiment(config=config, root=args.data_root, output_dir=args.output_dir)
    except Exception as exc:
        print(f"CP3 training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
