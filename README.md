# Turkish Smart Home Command Understanding

**CIF425 Individual Term Project**

This project classifies Turkish smart-home light commands into four intents using a fine-tuned Turkish DistilBERT model and will later demonstrate predictions with one simulated light. **CP3 model training and first evaluation are complete. The Streamlit application is not complete.** See [PROPOSAL.md](PROPOSAL.md) for the approved scope.

## CP2 dataset preparation

The data pipeline uses Amazon MASSIVE 1.1, Turkish locale (`tr-TR`), from the official [AmazonScience/MASSIVE Hugging Face repository](https://huggingface.co/datasets/AmazonScience/massive), under **CC BY 4.0**. It selects exactly `iot_hue_lighton`, `iot_hue_lightoff`, `iot_hue_lightdim`, and `iot_hue_lightup` and preserves official train, validation, and test partitions. The source revision is pinned in code and the executed revision, file checksums, actual row counts, cleaning audit, and statistics are recorded in the generated outputs.

### Measured CP2 data summary

The run used [official revision `bdbbb020e3ac75ee686f5187495995efb8d5a3b4`](https://huggingface.co/datasets/AmazonScience/massive/tree/bdbbb020e3ac75ee686f5187495995efb8d5a3b4/all_1.1). The Parquet source contains 598,728 / 105,716 / 154,648 rows across all locales for train / validation / test; after filtering `tr-TR`, the official partitions contain 11,514 / 2,033 / 2,974 rows. Of these, 327 / 51 / 94 rows belong to the four target intents before cleaning, and 265 / 40 / 70 remain after preparation (375 total).

| Intent | Train n (%) | Validation n (%) | Test n (%) | Total |
|---|---:|---:|---:|---:|
| `iot_hue_lighton` | 17 (6.42%) | 4 (10.00%) | 3 (4.29%) | 24 |
| `iot_hue_lightoff` | 116 (43.77%) | 11 (27.50%) | 29 (41.43%) | 156 |
| `iot_hue_lightdim` | 60 (22.64%) | 14 (35.00%) | 14 (20.00%) | 88 |
| `iot_hue_lightup` | 72 (27.17%) | 11 (27.50%) | 24 (34.29%) | 107 |

There were no missing labels among Turkish source records and no missing or empty utterances among selected target-intent records; normalization changed 0 selected utterances. The target filter excluded 16,049 non-target Turkish records. Deduplication found 42 normalized-duplicate groups; 5 conflicting-label groups (29 records) were excluded, then 39 same-split duplicates and 29 same-label cross-split duplicates were removed. The cleaned splits have no shared normalized text. `iot_hue_lighton` is sparsely represented (24 examples total, including 3 in test); its scope is unchanged, and per-class results should be interpreted with that limitation.

Prepared text lengths (characters, then whitespace-delimited words) were: train 5–97, mean 26.86, median 25; 1–12, mean 3.94, median 4. Validation 7–56, mean 27.45, median 26; 2–9, mean 4.13, median 4. Test 12–59, mean 27.17, median 26; 2–7, mean 3.94, median 4. Per-class values are in `results/text_length_statistics.csv` and `results/data_statistics.json`. Since the source already met NFC and whitespace rules, the before/after examples are unchanged, for example `banyodaki ışığı kapat` → `banyodaki ışığı kapat` and `olly holdeki ışığı kıs` → `olly holdeki ışığı kıs`.

Install the CP2 dependencies and run the complete download and preparation pipeline from the repository root:

```powershell
python -m pip install -r requirements.txt
python src/data_preparation.py
```

Run tests with:

```powershell
python -m pytest
```

See [data/README.md](data/README.md) for the preprocessing rules, file descriptions, offline rerun command, license, and data outputs. The pipeline writes complete cleaned partitions under `data/processed/` and a small real training sample at `data/sample/processed_sample.csv`. Raw and complete processed data are gitignored. Actual class counts and text length statistics are generated in `results/` from the downloaded source; they are not hardcoded.

The separate `data/external_test/natural_turkish_candidates.csv` file contains 80 AI-drafted Turkish candidate commands (20 per intent), all awaiting human review. They are not collected user data and have not been used for training or evaluation.

## CP3 model training and first evaluation

The first fine-tuning run used [`dbmdz/distilbert-base-turkish-cased`](https://huggingface.co/dbmdz/distilbert-base-turkish-cased), selected for Turkish and cased text. The model and tokenizer were loaded from the same immutable Hub revision, `8ecd4d034c2612d4c5940795b4f2552a9f3543d6`. Its pretrained language-model encoder was adapted to the four approved intents with a newly initialized classification head. Text casing and Turkish characters are preserved.

Training used the existing CP2 splits (265 train, 40 validation, 70 test), weighted cross-entropy with inverse-frequency class weights calculated from train only, AdamW, and FP16 mixed precision on the local CUDA GPU. The best checkpoint was chosen by validation macro-F1 at epoch 8; training completed 10 epochs (patience 3). The run used learning rate `2e-5`, batch size `8`, max sequence length `64`, weight decay `0.01`, and seed `425`. Training epochs took 27.96 seconds on an NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB; PyTorch CUDA 13.2). This timing covers the training loop, not model download or evaluation.

| Test result | DistilBERTurk | TF-IDF + Logistic Regression baseline |
|---|---:|---:|
| Accuracy | 0.8286 | 0.7857 |
| Macro precision | 0.7305 | 0.7155 |
| Macro recall | 0.7703 | 0.7352 |
| Macro F1 | 0.7333 | 0.7193 |

DistilBERTurk per-class test F1 was `lighton` 0.444 (support 3), `lightoff` 0.929 (29), `lightdim` 0.720 (14), and `lightup` 0.840 (24). In label order `lighton`, `lightoff`, `lightdim`, `lightup`, its confusion matrix (actual rows, predicted columns) was:

| Actual / Predicted | lighton | lightoff | lightdim | lightup |
|---|---:|---:|---:|---:|
| lighton | 2 | 0 | 0 | 1 |
| lightoff | 1 | 26 | 2 | 0 |
| lightdim | 0 | 1 | 9 | 4 |
| lightup | 3 | 0 | 0 | 21 |

The test set contains only three `lighton` examples, so its per-class score is highly uncertain. The model confused one `lighton` as `lightup` and three `lightup` as `lighton`; these results are an initial baseline, not evidence of robust generalization. Test rows were read only after the validation-selected checkpoint had been saved. The external Turkish candidate file was not used.

The training script and notebook share the same implementation. For the tested Windows CUDA environment, install dependencies and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe src\train_model.py
.\.venv\Scripts\python.exe -m pytest -q
```

The notebook at `notebooks/cp3_training.ipynb` is prepared for a Colab GPU runtime. It installs Transformers and scikit-learn without replacing Colab's preinstalled PyTorch; if CP2 split files are absent, it runs the CP2 pipeline first. The script also checks for identical utterances across splits and stops on leakage. Model weights are written locally to the gitignored `models/distilberturk-best/`; metrics, predictions, reports, configuration, history, and plots are written to `results/`. The full checkpoint is not committed.

## Repository structure

- `data/`: raw and prepared datasets, sample, and preparation documentation
- `src/`: data acquisition and preparation code
- `tests/`: preprocessing and leakage tests
- `results/`: calculated data statistics, distributions, and visualizations
- `notebooks/`: CP3 training notebook
- `app/`: future Streamlit application
- `report/`: final written report

## Sources and licenses

- [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive), Turkish (`tr-TR`) — CC BY 4.0
- [DistilBERTurk](https://huggingface.co/dbmdz/distilbert-base-turkish-cased) — CP3 fine-tuning checkpoint

## Timeline

- [x] CP1: proposal and repository structure — 2026-11-27
- [x] CP2: data preparation and statistics — 2026-12-04
- [x] CP3: initial trained model and evaluation — 2026-12-09
- [ ] Final: application, external evaluation, report — 2026-12-18

## AI assistance and third-party credits

Planning, code drafting, Turkish external-test candidate drafting, and documentation support: OpenAI ChatGPT. Amazon MASSIVE dataset is attributed to its authors and licensed CC BY 4.0. The student is responsible for reviewing and understanding the project materials.
