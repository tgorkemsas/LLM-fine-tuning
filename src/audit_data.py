"""Audit draft wording and verify selected CP3 labels against the original source."""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations

from src.data_preparation import (
    DATASET_REVISION, PROCESSED_DIR, RAW_DIR, ROOT, SPLITS, TARGET_INTENTS, class_names_from_schema,
    normalize_utterance, prepare_rows, read_source_partitions, resolve_label, select_sample, sha256_file,
)

CANDIDATES = ROOT / "data" / "external_test" / "natural_turkish_candidates.csv"
AUDIT_PATH = ROOT / "results" / "data_review_audit.json"
FIELDS = ("candidate_id", "intent", "utt", "source", "review_status")
PREFIX_TO_INTENT = dict(zip(("ON", "OFF", "DIM", "UP"), TARGET_INTENTS))
NEAR_THRESHOLD = 0.85
# Key notes by wording so that future edits cannot attach old notes to changed text.
NOTES = {
    "Lambayı da aç lütfen.": "TR-OFF-016 ile benzerlik bilinçli olarak korundu. Bu kayıt açma eylemi içeriyor.",
    "Lambayı da kapat lütfen.": "TR-ON-018 ile benzerlik bilinçli olarak korundu. Bu kayıt kapatma eylemi içeriyor.",
    "Bir tık kısar mısın?": "Işık açıkça belirtilmiyor. Bağlam dışında ses veya başka bir ayar kastedilebilir.",
    "Bu kadar parlak olmasın.": "Parlaklığın azaltılması ima ediliyor. Hangi nesnenin kastedildiği bağlama bağlı.",
    "Işığı kapatma sadece kıs.": "Olumsuz kapatma ifadesi var ancak açık istek ışığı kısmak. DIM etiketi tutarlı.",
    "Biraz daha loş olsun.": "Işığın açık olduğu ve mevcut parlaklığın azaltılacağı varsayılıyor.",
    "Bir tık daha parlak olsun.": "Mevcut bir parlaklık düzeyi ima ediliyor. Nesne açıkça belirtilmiyor.",
    "Biraz daha aydınlık olsun.": "Lamba kapalıysa açma, açıksa parlaklığı artırma isteği olarak okunabilir.",
    "Oda hâlâ karanlık biraz daha parlak olsun.": "Odanın karanlık olması açmayı da düşündürebilir. Lamba durumu açık değil.",
    "Bu parlaklık yetmiyor biraz artır.": "Artırma açık ancak hangi cihazın parlaklığı olduğu bağlama bağlı.",
    "Azıcık daha parlak yapar mısın?": "Artırma ima ediliyor. Hedef nesne belirtilmiyor.",
}
SOURCE_EXAMPLES = ("mutfaktaki ışıkları yükselt", "alexa evdeki ışıkları kapat lütfen")


def read_candidates() -> list[dict[str, str]]:
    with CANDIDATES.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected candidate CSV header {FIELDS}.")
        rows = []
        ids = set()
        for row in reader:
            if set(row) != set(FIELDS) or any(not (row[key] or "").strip() for key in FIELDS):
                raise ValueError(f"Missing or extra field on CSV line {reader.line_num}.")
            candidate_id = row["candidate_id"]
            id_match = re.fullmatch(r"TR-(ON|OFF|DIM|UP)-([0-9]{3})", candidate_id)
            if not id_match or not 1 <= int(id_match[2]) <= 20 or candidate_id in ids:
                raise ValueError(f"Invalid or repeated candidate ID: {candidate_id!r}.")
            if row["intent"] != PREFIX_TO_INTENT[id_match[1]]:
                raise ValueError(f"Intent does not match candidate ID {candidate_id}.")
            if row["source"] != "llm_generated_draft":
                raise ValueError(f"Unexpected synthetic provenance for {candidate_id}.")
            ids.add(candidate_id)
            rows.append(row)
    counts = Counter(row["intent"] for row in rows)
    if counts != {intent: 20 for intent in TARGET_INTENTS}:
        raise ValueError(f"Expected 20 candidates per intent. Got {dict(counts)}.")
    return rows


def similarity_key(text: str) -> str:
    # Turkish I/İ must map to ı/i. Keep Turkish letters and replace punctuation with spaces.
    turkish_lower = normalize_utterance(text).translate(str.maketrans({"I": "ı", "İ": "i"})).casefold()
    return " ".join("".join(" " if unicodedata.category(char).startswith("P") else char
                           for char in turkish_lower).split())


def compare(left: str, right: str, folded_left: str, folded_right: str) -> tuple[str, float] | None:
    if left == right:
        return "literal_exact", 1.0
    if not folded_left or not folded_right:
        return None
    if folded_left == folded_right:
        if normalize_utterance(left) == normalize_utterance(right):
            return "normalized_exact", 1.0
        return "case_punctuation_variant", 1.0
    # No string of these lengths can reach the threshold if this upper bound fails.
    if 2 * min(len(folded_left), len(folded_right)) < NEAR_THRESHOLD * (len(folded_left) + len(folded_right)):
        return None
    matcher = SequenceMatcher(None, folded_left, folded_right, autojunk=False)
    if matcher.quick_ratio() < NEAR_THRESHOLD:
        return None
    score = matcher.ratio()
    return ("near", round(score, 6)) if score >= NEAR_THRESHOLD else None


def massive_rows() -> tuple[dict, dict]:
    paths = {split: RAW_DIR / f"massive-{split}.parquet" for split in SPLITS}
    manifest = json.loads((RAW_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != DATASET_REVISION:
        raise ValueError("Local MASSIVE source revision does not match CP2.")
    for split, path in paths.items():
        if sha256_file(path) != manifest["parquet_sha256"][split]:
            raise ValueError(f"Original MASSIVE {split} file failed checksum verification.")
    raw, _, _ = read_source_partitions(paths)
    prepared = {}
    for split in SPLITS:
        with (PROCESSED_DIR / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
            prepared[split] = {(row["source_id"], row["intent"], row["utt"]) for row in csv.DictReader(handle)}
    return raw, prepared


def audit_candidates() -> dict:
    rows = read_candidates()
    raw, prepared = massive_rows()
    keys = {row["candidate_id"]: similarity_key(row["utt"]) for row in rows}
    internal_matches = defaultdict(list)
    massive_matches = defaultdict(list)
    pairs, source_matches = [], []
    for left, right in combinations(rows, 2):
        a, b = left["candidate_id"], right["candidate_id"]
        match = compare(left["utt"], right["utt"], keys[a], keys[b])
        if match:
            kind, score = match
            different_intent = left["intent"] != right["intent"]
            pairs.append({"first": a, "second": b, "kind": kind, "score": score,
                          "different_intent": different_intent})
            flag = ", farklı intent" if different_intent else ""
            internal_matches[a].append(f"{b} ({kind}, {score:.3f}{flag})")
            internal_matches[b].append(f"{a} ({kind}, {score:.3f}{flag})")
    for split in SPLITS:
        for source in raw[split]:
            source_text = source["raw_utt"]
            if not source_text:
                continue
            source_key = similarity_key(source_text)
            retained = (source["source_id"], source["intent"], normalize_utterance(source_text)) in prepared[split]
            for candidate in rows:
                candidate_id = candidate["candidate_id"]
                match = compare(candidate["utt"], source_text, keys[candidate_id], source_key)
                if not match:
                    continue
                kind, score = match
                different_intent = candidate["intent"] != source["intent"]
                source_matches.append({
                    "candidate_id": candidate_id, "split": split, "source_id": source["source_id"],
                    "source_intent": source["intent"], "source_utt": source_text, "kind": kind,
                    "score": score, "retained_in_cp2": retained,
                    "different_intent": different_intent,
                })
                stamp = "CP2" if retained else "raw only"
                flag = ", farklı intent" if different_intent else ""
                massive_matches[candidate_id].append(
                    f"{split}/{source['source_id']} ({stamp}, {kind}, {score:.3f}, {source['intent']}{flag})"
                )
    output = CANDIDATES.with_name("candidate_review_queue.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*FIELDS, "review_notes", "candidate_matches", "massive_matches"))
        writer.writeheader()
        for row in rows:
            candidate_id = row["candidate_id"]
            writer.writerow({**row, "review_notes": NOTES.get(row["utt"], ""),
                             "candidate_matches": " | ".join(internal_matches[candidate_id]),
                             "massive_matches": " | ".join(massive_matches[candidate_id])})
    return {
        "dataset_type": "AI-assisted synthetic external test candidates",
        "candidate_csv_sha256": sha256_file(CANDIDATES),
        "rows": len(rows),
        "intent_counts": dict(Counter(row["intent"] for row in rows)),
        "review_status_counts": dict(Counter(row["review_status"] for row in rows)),
        "flagged_rows": sum(bool(NOTES.get(r["utt"]) or internal_matches[r["candidate_id"]]
                                 or massive_matches[r["candidate_id"]]) for r in rows),
        "similarity_threshold": NEAR_THRESHOLD,
        "similarity_method": "SequenceMatcher on Turkish case-folded, punctuation-separated NFC text",
        "raw_massive_turkish_rows_compared": {split: len(raw[split]) for split in SPLITS},
        "prepared_cp2_rows_checked": {split: len(prepared[split]) for split in SPLITS},
        "candidate_pairs": pairs,
        "massive_pairs": source_matches,
    }


def audit_source() -> list[dict]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(RAW_DIR / "massive-test.parquet", columns=["id", "locale", "intent", "utt"])
    labels = class_names_from_schema(table.schema, "intent")
    selected = table.filter(pc.equal(table["locale"], "tr-TR"))
    found = [{"split": "test", "source_id": row["id"], "intent": resolve_label(row["intent"], labels),
              "utt": row["utt"]} for row in selected.to_pylist() if row["utt"] in SOURCE_EXAMPLES]
    if {row["utt"] for row in found} != set(SOURCE_EXAMPLES):
        raise ValueError("Could not verify both examples in the original test partition.")
    return found


def preprocessing_examples() -> dict:
    files = {split: RAW_DIR / f"massive-{split}.parquet" for split in SPLITS}
    source, _, _ = read_source_partitions(files)
    prepared, stats = prepare_rows(source)
    groups = defaultdict(list)
    outside = None
    for split, rows in source.items():
        for row in rows:
            if row["intent"] not in TARGET_INTENTS:
                if outside is None:
                    outside = {"split": split, "intent": row["intent"], "utt": row["raw_utt"]}
                continue
            text = normalize_utterance(row["raw_utt"])
            if text:
                groups[text].append({"split": split, "intent": row["intent"], "utt": text})
    conflict = next((g for g in groups.values() if len({r["intent"] for r in g}) > 1), [])
    same = next((g for g in groups.values() if len({r["intent"] for r in g}) == 1
                 and len({r["split"] for r in g}) == 1 and len(g) > 1), [])
    cross = next((g for g in groups.values() if len({r["intent"] for r in g}) == 1
                  and len({r["split"] for r in g}) > 1), [])
    sample = select_sample(prepared, seed=425)
    example = prepared["train"][0]["utt"]
    tokenization = {"text": example, "status": "Local checkpoint not available"}
    local = ROOT / "models" / "distilberturk-best"
    if local.is_dir():
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        encoded = tokenizer(example, truncation=True, max_length=64)
        tokenization = {"text": example, "tokens": tokenizer.convert_ids_to_tokens(encoded["input_ids"]),
                        "input_ids": encoded["input_ids"], "note": "Unpadded display of training tokenization."}
    return {"out_of_scope_removed": outside, "normalization_examples": stats["normalization_examples"],
            "conflicting_labels_removed": conflict, "same_split_duplicate": same,
            "cross_split_duplicate": cross, "seed_425_sample": [
                {"intent": r["intent"], "utt": r["utt"]} for r in sample
            ], "tokenization": tokenization}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates-only", action="store_true", help="Refresh only the external candidate audit.")
    args = parser.parse_args()
    result = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.is_file() else {}
    result.update(dataset_revision=DATASET_REVISION, candidate_audit=audit_candidates())
    if not args.candidates_only:
        result.update(original_massive_test_records=audit_source(), preprocessing_examples=preprocessing_examples())
    AUDIT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote candidate review queue and results/data_review_audit.json.")


if __name__ == "__main__":
    main()
