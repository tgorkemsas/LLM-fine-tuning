# Turkish Smart Home Light Control Using Fine-Tuned DistilBERTurk

CIF425 individual term project. Turkish-speaking users can type a command to control one simulated light. The supported intents are `iot_hue_lighton` (switch on), `iot_hue_lightoff` (switch off), `iot_hue_lightdim` (lower brightness) and `iot_hue_lightup` (raise brightness).

![Streamlit control panel](report/images/control_panel.png)

## Setup

The tested setup uses 64-bit Python 3.13.15 on Windows. The application and evaluation run on CPU. The initial model and dataset downloads need internet access. Cloning the private GitHub repository requires repository access.

```powershell
git clone https://github.com/tgorkemsas/CIF425-210129051.git
Set-Location CIF425-210129051
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activate the environment if you want to use the shorter commands below.

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly. The dependency file deliberately leaves PyTorch installation separate so a Colab CUDA runtime can keep its preinstalled build.

On Linux or macOS, create the environment with `python3.13 -m venv .venv`, activate it with `source .venv/bin/activate` and choose the CPU installation command for your platform. Then run `python -m pip install -r requirements.txt`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Model files and publication

The fine-tuned checkpoint is stored outside Git in `models/distilberturk-best/`. The local checkpoint contains `config.json`, `model.safetensors`, `tokenizer_config.json` and `tokenizer.json`.

The published checkpoint is available at [Hugging Face](https://huggingface.co/tgorkemsas/turkish-smart-home-light-distilberturk/tree/c01d3890c15ef0a8110b43e25e4b7de04e993851). `model_hub.json` pins that revision and records SHA-256 hashes for all four files.

From a clean checkout, download and verify the published files using the command below. The app can also load the pinned Hub revision directly when the local directory is absent.

```powershell
python -m src.download_model
```

The model card is in [report/model_card.md](report/model_card.md).

## Run the application

Start Streamlit from the repository root. The app downloads the pinned public checkpoint on first inference if the local copy is absent. Running the application does not require model training or a Hugging Face account.

```powershell
python -m streamlit run app/app.py
```

The panel shows the virtual light, stored brightness, command input, four probabilities and session history. Reset restores OFF and 60% brightness. On and off preserve the stored brightness. Dim and up change it by 20 percentage points while the light is on, bounded to 10–100%. Adjustments while off leave it off.

## Data and evaluation

[Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) is licensed under CC BY 4.0. The pipeline uses `tr-TR` at revision `bdbbb020e3ac75ee686f5187495995efb8d5a3b4`. It preserves official partitions, removes conflicting and duplicate normalized text, and retains Turkish casing and characters. The prepared counts are 265 train, 40 validation and 70 test. [Data documentation](data/README.md) describes the source and cleaning counts.

```powershell
python src/data_preparation.py
python -m src.evaluate official --output-dir "$env:TEMP\cif425-evaluation"
python -m pytest -q
```

The official evaluator uses the saved model and fits the TF-IDF and logistic regression baseline on train only. The command above sends fresh evaluation outputs to a temporary folder. The official test has three lighton examples. See the [classification report](results/classification_report.csv), [confusion matrix](results/confusion_matrix.png) and [final report](report/report.md).

## Training reproduction

The existing CP3 checkpoint was selected at epoch 8 after a 10-epoch run. Training took 27.96 seconds on an RTX 3050 Ti Laptop GPU, excluding download and final evaluation. The seed was 425, learning rate 2e-5, batch size 8, maximum length 64, weight decay 0.01 and patience 3. Training uses class weights from train only and selects by validation macro F1.

For reproduction, use a separate working copy because training writes checkpoint and result files. Install a suitable PyTorch build for that environment. The tested Windows CUDA build was `torch==2.15.0+cu132` from the PyTorch CUDA 13.2 index. The [Colab notebook](notebooks/cp3_training.ipynb) preserves the runtime PyTorch installation.

```powershell
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python src/train_model.py
```

## External evaluation

The user-guided external test consists of 40 Turkish smart home commands based on the project owner's everyday speaking habits. The project owner determined the preferred vocabulary, sentence patterns, and command structures. Each command was individually reviewed, retained or revised according to the owner's natural language preferences, and approved before evaluation.

### Human-reviewed synthetic test

The project owner approved all 80 AI-assisted Turkish commands and their intent labels before prediction. Each class has 20 examples. The five near pairs identified in the audit were deliberately retained. The [frozen CSV](data/external_test/natural_turkish_candidates.csv) and [freeze manifest](data/external_test/synthetic_external_manifest.json) preserve the approved data and its SHA-256.

| Test set | Classifier | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| Official MASSIVE (70) | DistilBERTurk | 0.8286 | 0.7305 | 0.7703 | 0.7333 |
| Official MASSIVE (70) | TF-IDF + logistic regression | 0.7857 | 0.7155 | 0.7352 | 0.7193 |
| Synthetic external (80) | DistilBERTurk | 0.8250 | 0.8280 | 0.8250 | 0.8164 |
| Synthetic external (80) | TF-IDF + logistic regression | 0.7125 | 0.7984 | 0.7125 | 0.6896 |
| User-Guided External Test (40) | DistilBERTurk | 0.9500 | 0.9523 | 0.9500 | 0.9499 |
| User-Guided External Test (40) | TF-IDF + logistic regression | 0.9750 | 0.9773 | 0.9750 | 0.9749 |

On the synthetic set, DistilBERTurk scored 82.50% accuracy versus 71.25% for the baseline, an advantage of 11.25 percentage points in accuracy and 12.68 points in macro F1. Its official test accuracy was 82.86%. Synthetic recall was 55% for lighton, 100% for lightoff, 90% for lightdim and 85% for lightup. Nine of the 14 synthetic errors came from the lighton class, which has 17 examples in training. The official and synthetic sets differ in class distribution and wording source. Training imbalance and possible MASSIVE label mismatches (records 288, 1993, 286 and 5047) could be related to the observed errors. [Error analysis](report/report.md#6-evaluation-and-error-analysis) · [Synthetic metrics](results/external_synthetic_test_metrics.json) · [Model errors](results/external_synthetic_test_misclassified_examples.csv) · [Baseline errors](results/external_synthetic_test_baseline_misclassified_examples.csv)

Run the frozen evaluation with the saved CP3 model on CPU. The baseline is fitted on CP2 train only.

```powershell
python -m src.evaluate external --csv data/external_test/natural_turkish_candidates.csv --manifest data/external_test/synthetic_external_manifest.json --output-dir "$env:TEMP\cif425-evaluation"
```

### User-Guided External Test results

The project's saved DistilBERTurk checkpoint correctly classified 38 of 40 commands on CPU. The baseline, fitted on CP2 train, classified 39 correctly. Both got all Light ON and Light OFF commands right. DistilBERTurk predicted ON for one DIM command and DIM for one UP command. The baseline's only error was a DIM command predicted as UP. [Metrics and confusion matrices](results/external_user_guided_test_metrics.json) · [Model errors](results/external_user_guided_test_misclassified_examples.csv) · [Baseline errors](results/external_user_guided_test_baseline_misclassified_examples.csv)

### Independent human-written test

Independent commands have not been collected. Follow the [collection guide](data/external_test/collection_guide.md) and use a separate CSV and manifest. The evaluator records independent results under a separate prefix.

```powershell
python -m src.evaluate freeze --csv data/external_test/private/independent.csv --manifest data/external_test/private/independent.json --kind independent --collection-note "Describe the actual collection and review method"
python -m src.evaluate external --csv data/external_test/private/independent.csv --manifest data/external_test/private/independent.json --output-dir data/external_test/private/results
```

The evaluator rejects changed files and exact normalized overlap with prepared MASSIVE data.

## Limitations and ethics

The classifier always selects one of four intents, so it cannot reliably reject unrelated commands. The softmax scores do not provide calibrated confidence. The app operates a simulation and does not communicate with physical IoT devices. Commands entered in the panel appear in session history. The independent collection guide asks participants to avoid including personal information in commands.

The User-Guided External Test reflects a single user's speech habits. Its high scores provide evidence for those commands and cannot be generalized to all Turkish-speaking users.

## Verification and submission

The unit tests run without a GPU or network. The optional Edge browser smoke check starts the real app, exercises light transitions and saves a screenshot. It requires Playwright and the installed Edge executable.

The final Windows audit used a clean CPU environment. It installed `requirements.txt`, passed `pip check`, downloaded the four published model files anonymously and verified their hashes. It also prepared MASSIVE, reproduced the official and synthetic metrics, passed all 26 tests and checked Streamlit's health endpoint. The Edge check covered all four intents, the brightness limits, empty input, history and reset. The [CPU smoke results](results/cpu_inference_smoke.json) contain four actual predictions.

```powershell
python tests/smoke_inference.py
```

```powershell
python -m pip install playwright==1.66.0
python tests/browser_smoke.py --screenshots "$env:TEMP\cif425-browser"
```

The GitHub API check on 18 December 2026 confirmed the repository was private and `cagataytulu`, its only collaborator apart from the owner, had write access. Keep raw data, processed data, virtual environments, caches, tokens and model weights out of Git.

## Sources and credits

The [DistilBERTurk base model](https://huggingface.co/dbmdz/distilbert-base-turkish-cased) is distributed under MIT. Amazon Science and the MASSIVE authors provide the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project uses Hugging Face Transformers, PyTorch, scikit-learn and Streamlit.

The project was developed under the student's direction, including problem selection, scope definition, dataset and model selection, application design, and evaluation decisions. ChatGPT was used as an assistant for technical discussions, planning, synthetic test data drafting, and documentation. Codex was used as a coding assistant for implementation, testing, debugging, and technical verification. The student reviewed the generated outputs, made project-specific decisions, and approved the final implementation and evaluation results.
