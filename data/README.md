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

## Separate natural Turkish external-test candidates

`data/external_test/natural_turkish_candidates.csv` contains 80 LLM-generated draft utterances, 20 for each of the four intents. They were composed directly in Turkish from the project intent definitions, using varied short commands, polite requests, and conversational phrasing; they were not translated from English and do not rewrite MASSIVE examples. Every row is marked `source=llm_generated_draft` and `review_status=needs_human_review`.

These are candidate examples, not commands collected from real users. They are separate from the raw and prepared MASSIVE datasets and the training sample, and have not been used for training or evaluation. A human must review wording and labels before any future external evaluation.

Duplicate audit used the pipeline's NFC and whitespace normalization. The 80 candidates contain no normalized duplicates and have no exact normalized match against any Turkish utterance in the original MASSIVE train, validation, or test partition. A character-similarity screen found no remaining pair with a `difflib.SequenceMatcher` ratio of 0.82 or higher. During drafting, the original `TR-OFF-018` wording (`Lamba yanıyor kapatır mısın?`) was replaced because it was too close to `TR-OFF-001`; the final `TR-OFF-018` is `Elektrik boşa gitmesin lambayı kapat.` No final candidate was discarded. No clear cross-intent ambiguity was found in the final wording review; all candidates remain pending human review.

| Intent | Candidate count |
|---|---:|
| `iot_hue_lighton` | 20 |
| `iot_hue_lightoff` | 20 |
| `iot_hue_lightdim` | 20 |
| `iot_hue_lightup` | 20 |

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
