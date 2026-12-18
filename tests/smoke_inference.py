"""Run the real fine-tuned checkpoint on CPU and record a small smoke check."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.data_preparation import TARGET_INTENTS
from src.inference import LightClassifier

COMMANDS = (
    "Lambayı yakar mısın?",
    "Işığı kapat lütfen.",
    "Parlaklığı biraz azalt.",
    "Işığın parlaklığını artır.",
)


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.perf_counter()
    classifier = LightClassifier.load()
    device = next(classifier.model.parameters()).device.type
    assert device == "cpu", f"Expected CPU inference, got {device}"
    predictions = classifier.predict_many(COMMANDS)
    rows = []
    for text, expected, prediction in zip(COMMANDS, TARGET_INTENTS, predictions, strict=True):
        assert prediction.intent == expected, (text, expected, prediction.intent)
        assert set(prediction.probabilities) == set(TARGET_INTENTS)
        assert abs(sum(prediction.probabilities.values()) - 1) < 1e-5
        rows.append({"utt": text, "expected_example_intent": expected, "predicted_intent": prediction.intent,
                     "confidence": prediction.confidence, "probabilities": prediction.probabilities})
    result = {"device": device,
              "load_and_predict_seconds": time.perf_counter() - start, "examples": rows}
    output = ROOT / "results" / "cpu_inference_smoke.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"CPU smoke check passed. Results saved to {output}.")


if __name__ == "__main__":
    main()
