# Data

## Source and license

The pipeline uses the official [AmazonScience/MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) dataset, configuration `all_1.1`, and filters its records to locale `tr-TR`. MASSIVE is distributed under **CC BY 4.0**. The exact Hugging Face repository revision and SHA-256 checksums for the downloaded partition files are written to `data/raw/massive_1.1/source_manifest.json` and copied into `results/data_statistics.json`.

The pinned Parquet files are the dataset repository's official Hugging Face Parquet representation at revision `bdbbb020e3ac75ee686f5187495995efb8d5a3b4`. The pipeline reads this versioned source directly so it does not depend on a moving custom loader. The inspected files store `intent` as `int64`; the script reads the 60 Hugging Face `ClassLabel` names from Parquet schema metadata and resolves IDs using that mapping. The per-partition field types and IDs for the four target labels are recorded in the source manifest. The script never guesses an integer-to-label mapping.

## Download and prepare

From the repository root, install the pinned dependencies and run:

The package pins and end-to-end pipeline were tested with Python 3.13.15.

```powershell
python -m pip install -r requirements.txt
python src/data_preparation.py
```

To rerun preparation from previously downloaded raw files without a network request:

```powershell
python src/data_preparation.py --skip-download
```

Raw source files are retained under `data/raw/massive_1.1/`; the full prepared partitions are written under `data/processed/`. Both directories are excluded from Git. Only the small, real, train-partition sample is committed at `data/sample/processed_sample.csv`. It is selected reproducibly by drawing up to five examples per class from prepared train with seed `425`, rather than taking the first five rows.

## Cleaning and leakage rules

The pipeline selects only `iot_hue_lighton`, `iot_hue_lightoff`, `iot_hue_lightdim`, and `iot_hue_lightup`, uses raw `utt` text, removes missing labels and missing/empty utterances, applies Unicode NFC, trims surrounding whitespace, and collapses repeated Unicode whitespace. It preserves Turkish characters, punctuation, and letter case. It does not lowercase or transliterate.

Exact duplicates are detected after normalization. All records for normalized text with conflicting intent labels are removed. For identical normalized text with the same label across official partitions, one copy is retained with priority **train, validation, test**; duplicates within the winning split also keep the first source row. No row is moved between official splits. The script asserts that final normalized utterances do not overlap across splits.

Every run calculates source and Turkish-locale row counts, target-intent counts, removals, duplicate/conflict counts, class distributions, per-split/per-class character and word lengths, and before/after normalization examples. Actual values are in `results/data_statistics.json`, `results/class_distribution.csv`, and `results/text_length_statistics.csv`.

## Measured CP2 statistics

The run used [AmazonScience/MASSIVE revision `bdbbb020e3ac75ee686f5187495995efb8d5a3b4`](https://huggingface.co/datasets/AmazonScience/massive/tree/bdbbb020e3ac75ee686f5187495995efb8d5a3b4/all_1.1), configuration `all_1.1`, filtered to `tr-TR`:

| Split | Source Parquet rows, all locales | Turkish rows | Four target intents before cleaning | Final rows |
|---|---:|---:|---:|---:|
| Train | 598,728 | 11,514 | 327 | 265 |
| Validation | 105,716 | 2,033 | 51 | 40 |
| Test | 154,648 | 2,974 | 94 | 70 |

| Intent | Train n (%) | Validation n (%) | Test n (%) | Total after cleaning |
|---|---:|---:|---:|---:|
| `iot_hue_lighton` | 17 (6.42%) | 4 (10.00%) | 3 (4.29%) | 24 |
| `iot_hue_lightoff` | 116 (43.77%) | 11 (27.50%) | 29 (41.43%) | 156 |
| `iot_hue_lightdim` | 60 (22.64%) | 14 (35.00%) | 14 (20.00%) | 88 |
| `iot_hue_lightup` | 72 (27.17%) | 11 (27.50%) | 24 (34.29%) | 107 |

Cleaning counts by split:

| Split | Missing labels | Non-target intents | Missing or empty utterances | Normalization changed | Conflicting-label records excluded | Same-split duplicates removed | Cross-split duplicates removed | Final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 0 | 11,187 | 0 | 0 | 23 | 39 | 0 | 265 |
| Validation | 0 | 1,982 | 0 | 0 | 1 | 0 | 10 | 40 |
| Test | 0 | 2,880 | 0 | 0 | 5 | 0 | 19 | 70 |

Across the splits, 472 target-intent rows became 375 prepared rows. Duplicate analysis found 42 normalized-duplicate groups and 26 groups shared across splits. Five label-conflict groups (29 records) were excluded; 39 extra same-split rows and 29 same-label cross-split rows were removed. No target class is missing, but `iot_hue_lighton` has only 24 prepared examples (17 train, 4 validation, 3 test), so its held-out metrics will be especially uncertain.

Character length (minimum–maximum; mean; median) and whitespace-delimited word length for all prepared examples are: train 5–97; 26.86; 25 characters and 1–12; 3.94; 4 words; validation 7–56; 27.45; 26 characters and 2–9; 4.13; 4 words; test 12–59; 27.17; 26 characters and 2–7; 3.94; 4 words. Exact per-class statistics are generated in the results files. Normalization did not change any selected source text; examples are `banyodaki ışığı kapat` → `banyodaki ışığı kapat` and `olly holdeki ışığı kıs` → `olly holdeki ışığı kıs`.

## Human-reviewed synthetic Turkish external test

`data/external_test/natural_turkish_candidates.csv` contains 80 Turkish commands created with AI assistance, with 20 examples for each of the four intents. They were drafted directly in Turkish from the project intent definitions. Every row retains `source=llm_generated_draft` as its provenance and has `review_status=human_verified` after the project owner approved all final texts and labels. The [freeze manifest](external_test/synthetic_external_manifest.json) records the SHA-256 and the review attestation before evaluation.

The synthetic dataset was used for external testing only. Independent human-written data has its own [collection guide](external_test/collection_guide.md) and evaluation path.

The audit found zero literal or NFC-and-whitespace exact duplicates within the dataset or against the original Turkish MASSIVE splits. A second pass applied Turkish case folding, ignored punctuation differences and used a `SequenceMatcher` cutoff of 0.85. It found five near pairs within the dataset, which the project owner chose to keep before freezing. It found zero case or punctuation variants and zero near pairs against MASSIVE at that cutoff. The [review queue](external_test/candidate_review_queue.csv) and [audit details](../results/data_review_audit.json) list the findings.

Refresh the audit with `python -m src.audit_data --candidates-only`. This command reads the existing MASSIVE files and updates the review queue.

| Intent | Candidate count |
|---|---:|
| `iot_hue_lighton` | 20 |
| `iot_hue_lightoff` | 20 |
| `iot_hue_lightdim` | 20 |
| `iot_hue_lightup` | 20 |

## User-Guided External Test

[`user_guided_external_test.csv`](external_test/user_guided_external_test.csv) contains 40 Turkish commands, with ten examples per intent. The CSV records user-guided AI assistance and human verification. The wording reflects one user's speech habits.

Before any predictions, the project owner approved new wording for `UG-DIM-02`, `UG-OFF-08` and `UG-OFF-09` solely to remove the three normalized MASSIVE train matches. The other 37 commands and all intent labels were retained. The [revised overlap audit](../results/external_user_guided_test_overlap_audit.json) found zero exact or normalized matches, including case and punctuation variants, across the 16,521 original Turkish MASSIVE records and the 80 frozen synthetic examples. At the same 0.85 character similarity cutoff it found 11 near pairs within the new set, five against the synthetic set, and 37 against MASSIVE. Room names and recurring action templates account for some of these pairs. The approved near matches were retained.

The [User-Guided External Test manifest](external_test/user_guided_external_manifest.json) records the SHA-256 of the approved CSV. The CPU evaluator uses the saved DistilBERTurk model and the TF-IDF + Logistic Regression baseline fitted on CP2 train. Its files use the separate `external_user_guided_test_` prefix.

```powershell
python -m src.evaluate external --csv data/external_test/user_guided_external_test.csv --manifest data/external_test/user_guided_external_manifest.json --output-dir "$env:TEMP\cif425-evaluation"
```

## Outputs

- `raw/massive_1.1/`: original downloaded Parquet partitions and source manifest (gitignored).
- `processed/{train,validation,test}.csv`: complete cleaned Turkish target-intent partitions (gitignored).
- `sample/processed_sample.csv`: up to five real prepared training examples per target class.
- `../results/data_statistics.json`: source revision/checksums, counts, cleaning audit, length summaries, and leakage check.
- `../results/class_distribution.csv`: prepared counts and percentages for every class and split.
- `../results/text_length_statistics.csv`: character and word length summaries by split and class.
- `../results/class_distribution.png`: class counts by split.
- `../results/text_length_distribution.png`: character and word length histograms by split.

CP2 covers data acquisition and preparation only. It does not train the planned model or implement the Streamlit app.
