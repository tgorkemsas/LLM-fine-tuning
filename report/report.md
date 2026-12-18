# Turkish Smart Home Light Control Using Fine-Tuned DistilBERTurk

## 1. Problem and Motivation

Turkish-speaking users may prefer to control a light with short written commands such as “Işığı kapat.” A language model can classify varied wording into a small set of actions. This project evaluates that approach for one simulated light. It targets users who want a simple text interface for switching a light on or off and changing its brightness.

## 2. Dataset

The project uses the Turkish `tr-TR` records of [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source is pinned to [revision bdbbb020e3ac75ee686f5187495995efb8d5a3b4](https://huggingface.co/datasets/AmazonScience/massive/tree/bdbbb020e3ac75ee686f5187495995efb8d5a3b4/all_1.1).

The official train, validation and test Parquet files contain 598,728, 105,716 and 154,648 rows across locales. The Turkish subsets contain 11,514, 2,033 and 2,974 rows. Filtering to the four light intents produced 327, 51 and 94 rows before cleaning. The prepared partitions contain 265, 40 and 70 rows.

| Intent | Train | Validation | Test |
|---|---:|---:|---:|
| lighton | 17 | 4 | 3 |
| lightoff | 116 | 11 | 29 |
| lightdim | 60 | 14 | 14 |
| lightup | 72 | 11 | 24 |

The secondary test set contains 80 Turkish commands created with AI assistance and approved by the project owner. Section 7 reports its results and describes the separate procedure for collecting independent human-written commands.

## 3. Data Preparation and Preprocessing

The acquisition script reads the official Parquet files and resolves integer intent IDs from their ClassLabel metadata. It selects Turkish records and the four target labels. For example, the real source command “beni cuma günü sabah dokuzda uyandır” has the `alarm_set` label and is excluded. No missing labels or missing or empty target utterances were found.

Text is normalized to Unicode NFC and whitespace is trimmed and collapsed. Turkish letters, punctuation and case are retained. The selected source texts already met these rules. For example, `banyodaki ışığı kapat` remains `banyodaki ışığı kapat`. The audit records exact before and after values.

Duplicate checks use normalized text. Five groups with conflicting labels accounted for 29 removed records. For example, “ışıkları daha parlak yap” appeared with both lightup and lighton labels. Both labels were excluded for this text. Three train copies of “parlaklığı azalt” illustrate same-split deduplication, which retains one. “yatak odasındaki ışıkları kapat” occurred in train and validation. The train copy was retained. Across the dataset, 39 same-split duplicates and 29 same-label cross-split duplicates were removed after conflict handling. The final partitions have no shared normalized text. No record was moved between official partitions.

The cased tokenizer converts text to model tokens with truncation and padding to 64 tokens. The real train text “yatma vakti” becomes `[CLS], yat, ##ma, vakti, [SEP]` before padding. Class imbalance is addressed with training-only inverse-frequency loss weights. The committed sample selects up to five train examples per class with seed 425. One selected lighton example is “ışık başlasın.”

The [audit](../results/data_review_audit.json) contains real examples and the selected sample. The [class distribution](../results/class_distribution.png) and [text lengths](../results/text_length_distribution.png) show the prepared data.

## 4. Model Architecture

[DistilBERTurk](https://huggingface.co/dbmdz/distilbert-base-turkish-cased) is a cased Turkish encoder. Its Turkish pretraining and compact architecture motivated its use for short commands. A sequence classification head maps the encoded representation to four logits. The head was newly initialized and all model parameters were passed to the optimizer for fine-tuning. Softmax converts logits to a distribution over the four supported intents.

The [published CP3 checkpoint](https://huggingface.co/tgorkemsas/turkish-smart-home-light-distilberturk/tree/c01d3890c15ef0a8110b43e25e4b7de04e993851) can be downloaded anonymously. The repository pins this revision and the four file hashes in [model_hub.json](../model_hub.json).

## 5. Training

The run used AdamW, learning rate 2e-5, batch size 8, maximum 10 epochs, maximum length 64, weight decay 0.01 and seed 425. Weighted cross-entropy used weights of 3.8971, 0.5711, 1.1042 and 0.9201 in lighton, lightoff, lightdim and lightup order. These were computed from train counts only.

Validation macro F1 selected the checkpoint. Early stopping had patience 3 and the run reached its maximum of 10 epochs. Epoch 8 was selected with validation accuracy 0.9750 and macro F1 0.9799. The training loop took 27.96 seconds on an NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GiB of memory, using CUDA mixed precision. The time excludes model download and final evaluation. The [loss and validation curves](../results/loss_curves.png) show the run.

## 6. Evaluation and Error Analysis

The baseline uses word unigram and bigram TF-IDF features with balanced logistic regression, fitted on train only. The selected checkpoint and baseline were evaluated on the 70 prepared test examples.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| DistilBERTurk | 0.8286 | 0.7305 | 0.7703 | 0.7333 |
| TF-IDF + logistic regression | 0.7857 | 0.7155 | 0.7352 | 0.7193 |

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| lighton | 0.333 | 0.667 | 0.444 | 3 |
| lightoff | 0.963 | 0.897 | 0.929 | 29 |
| lightdim | 0.818 | 0.643 | 0.720 | 14 |
| lightup | 0.808 | 0.875 | 0.840 | 24 |

The [confusion matrix](../results/confusion_matrix.png) shows one lighton predicted as lightup and three lightup predictions as lighton. Four lightdim examples were predicted as lightup. The macro F1 improvement over the baseline is approximately 0.014. The small test set makes that difference uncertain.

Rows show the actual intent and columns show the predicted intent.

| Actual / predicted | lighton | lightoff | lightdim | lightup |
|---|---:|---:|---:|---:|
| lighton | 2 | 0 | 0 | 1 |
| lightoff | 1 | 26 | 2 | 0 |
| lightdim | 0 | 1 | 9 | 4 |
| lightup | 3 | 0 | 0 | 21 |

Four Turkish source records illustrate possible annotation mismatches. The original labels and existing CP3 test predictions are shown below.

| MASSIVE split and ID | Source utterance | Original label | CP3 test prediction | Wording |
|---|---|---|---|---|
| Train 288 | “ışığı aç” | lightup | — | “Aç” is a request to turn the light on. |
| Test 1993 | “ışıkları açabilir misin” | lightup | lightup | The request reads as turning the lights on. CP3 counted this prediction as correct under the source label. |
| Test 286 | “mutfaktaki ışıkları yükselt” | lighton | lightup | “Yükselt” suggests increasing brightness. CP3 counted this prediction as incorrect. |
| Test 5047 | “alexa evdeki ışıkları kapat lütfen” | lightdim | lightoff | “Kapat” explicitly asks to turn the lights off. CP3 counted this prediction as incorrect. |

The training example could associate wording about turning on with the lightup class. Its individual effect on the trained model is unknown. The test examples show how annotation choices can affect both correct and incorrect counts. These are interpretations of the Turkish wording, and any unstated context could affect the intended action. The published CP3 scores use the original MASSIVE labels. The [test predictions](../results/test_predictions.csv) and [error list](../results/misclassified_examples.csv) record those outcomes. The lightdim example “ışıkları loşa çevir” was predicted as lightup even though the wording explicitly asks for dimmer lights. That case appears to be a model error given the wording.

## 7. External Testing

The user-guided external test consists of 40 Turkish smart home commands based on the project owner's everyday speaking habits. The project owner determined the preferred vocabulary, sentence patterns, and command structures. Each command was individually reviewed, retained or revised according to the owner's natural language preferences, and approved before evaluation.

### Human-reviewed synthetic test

The 80 Turkish commands were created with AI assistance, with 20 for each intent. The project owner reviewed and approved all final utterances and labels before predictions. The audit found no exact matches against Turkish MASSIVE records after normalizing case and punctuation. The five near pairs within the synthetic set were deliberately retained. The [freeze manifest](../data/external_test/synthetic_external_manifest.json) records the SHA-256 of the [approved CSV](../data/external_test/natural_turkish_candidates.csv).

The saved CP3 checkpoint ran on CPU. The TF-IDF and logistic regression baseline was fitted on the 265 CP2 training examples. The two classifiers were scored on the same frozen 80 commands. The official MASSIVE scores below come from the existing CP3 evaluation.

| Test set | Classifier | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| Official MASSIVE (70) | DistilBERTurk | 0.8286 | 0.7305 | 0.7703 | 0.7333 |
| Official MASSIVE (70) | TF-IDF + logistic regression | 0.7857 | 0.7155 | 0.7352 | 0.7193 |
| Synthetic external (80) | DistilBERTurk | 0.8250 | 0.8280 | 0.8250 | 0.8164 |
| Synthetic external (80) | TF-IDF + logistic regression | 0.7125 | 0.7984 | 0.7125 | 0.6896 |

| Intent | Support | DistilBERTurk precision | Recall | F1 | Baseline precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lighton | 20 | 0.8462 | 0.5500 | 0.6667 | 1.0000 | 0.3000 | 0.4615 |
| lightoff | 20 | 0.8696 | 1.0000 | 0.9302 | 0.6667 | 0.9000 | 0.7660 |
| lightdim | 20 | 0.8571 | 0.9000 | 0.8780 | 0.9333 | 0.7000 | 0.8000 |
| lightup | 20 | 0.7391 | 0.8500 | 0.7907 | 0.5938 | 0.9500 | 0.7308 |

DistilBERTurk got 66 commands right and the baseline got 57 right. That is an advantage of 11.25 percentage points in accuracy and 12.68 points in macro F1. Of the model's 14 errors, nine were lighton commands. Six of those were predicted as lightup and three as lightoff. Three lightup commands were predicted as lightdim. The [model confusion matrix](../results/external_synthetic_test_confusion_matrix.png), [baseline confusion matrix](../results/external_synthetic_test_baseline_confusion_matrix.png), [14 model errors](../results/external_synthetic_test_misclassified_examples.csv) and [23 baseline errors](../results/external_synthetic_test_baseline_misclassified_examples.csv) show the full results.

DistilBERTurk's accuracy was close across the two sets, while its macro F1 rose from 0.7333 to 0.8164. The baseline's macro F1 fell from 0.7193 to 0.6896. The synthetic set has equal class sizes and a different wording source from MASSIVE, so the score differences cannot isolate the effect of wording. The five retained near pairs also limit how much variety the 80 commands capture.

### User-Guided External Test results

The saved DistilBERTurk checkpoint and the baseline fitted on CP2 train were evaluated on the frozen 40 commands on CPU. The [freeze manifest](../data/external_test/user_guided_external_manifest.json) records the approved CSV hash. The [pre-evaluation audit](../results/external_user_guided_test_overlap_audit.json) records the three replacements approved by the project owner solely to resolve normalized overlap, before any predictions. The final audit found no exact or normalized overlaps with Turkish MASSIVE or the 80 synthetic commands.

| Test set | Classifier | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| Official MASSIVE (70) | DistilBERTurk | 0.8286 | 0.7305 | 0.7703 | 0.7333 |
| Official MASSIVE (70) | TF-IDF + logistic regression | 0.7857 | 0.7155 | 0.7352 | 0.7193 |
| Synthetic external (80) | DistilBERTurk | 0.8250 | 0.8280 | 0.8250 | 0.8164 |
| Synthetic external (80) | TF-IDF + logistic regression | 0.7125 | 0.7984 | 0.7125 | 0.6896 |
| User-Guided External Test (40) | DistilBERTurk | 0.9500 | 0.9523 | 0.9500 | 0.9499 |
| User-Guided External Test (40) | TF-IDF + logistic regression | 0.9750 | 0.9773 | 0.9750 | 0.9749 |

Both models scored higher on the user-guided set than on either earlier set. The baseline was ahead by one example on this set. Both classified all ten ON and all ten OFF commands correctly. DistilBERTurk classified nine DIM and nine UP commands correctly, while the baseline classified nine DIM and all ten UP commands correctly.

The overlap screen flagged 37 near pairs against the original Turkish MASSIVE splits at the 0.85 cutoff. Of the 26 train pairs, 18 involved records kept in CP2 train. Some pairs share phrasing while asking for different actions. These matches describe lexical similarity and do not establish why either model scored higher on this set.

DistilBERTurk predicted ON for “Film izleyeceğim, ışıkların parlaklığını düşür.” and DIM for “Lambanın parlaklığını en yüksek seviyeye çıkar.” The wording requests a brightness decrease and increase, respectively. The baseline predicted UP for “Işıklar biraz daha loş olsun.”, which asks for dimmer lighting. The [model confusion matrix](../results/external_user_guided_test_confusion_matrix.png), [baseline confusion matrix](../results/external_user_guided_test_baseline_confusion_matrix.png), [model errors](../results/external_user_guided_test_misclassified_examples.csv) and [baseline errors](../results/external_user_guided_test_baseline_misclassified_examples.csv) give the full breakdown.

### Independent human-written test

Independent data collection is pending. The [collection guide](../data/external_test/collection_guide.md) describes collecting original commands from consenting participants without personal information and freezing them before prediction. The evaluator provides a separate output prefix for that set.

## 8. End-to-End Application

The Streamlit interface loads the saved model once and runs inference on CPU. It displays the predicted intent, softmax scores, a simulated lamp and session history. The lamp starts off with stored brightness at 60%. Switching on uses the stored value. Switching off retains it. Brightness changes by 20 percentage points while on, within 10% and 100%. An adjustment while off leaves the light off and displays a message.

The real browser check exercised on, dim, up, off, an adjustment while off, and reset. The screenshot below was captured from the running application with the fine-tuned checkpoint.

![Streamlit control panel with a light-on prediction](images/control_panel.png)

![Streamlit control panel after dimming with session history](images/control_panel_brightness.png)

## 9. Limitations and Ethics

The classifier always selects one of four intents and cannot reliably reject unsupported or ambiguous commands. Softmax confidence is not calibrated. Lighton has 17 training examples and three examples in the official test set. Limited training coverage and possible MASSIVE label mismatches could contribute to the observed errors. This experiment does not establish their individual effects. The application operates a simulated light without physical IoT integration.

MASSIVE is attributed to Amazon Science and its authors under CC BY 4.0. The base model is distributed under MIT. Independent collection should minimize personal information, obtain appropriate consent and follow applicable KVKK requirements and institutional guidance. No participant identities are needed for this study.

The User-Guided External Test represents one user's speech habits. The repeated room and brightness templates reduce the range of phrasing tested. Its scores cannot be generalized to all Turkish-speaking users.

The project was developed under the student's direction, including problem selection, scope definition, dataset and model selection, application design, and evaluation decisions. ChatGPT was used as an assistant for technical discussions, planning, synthetic test data drafting, and documentation. Codex was used as a coding assistant for implementation, testing, debugging, and technical verification. The student reviewed the generated outputs, made project-specific decisions, and approved the final implementation and evaluation results.
