# Turkish Smart Home Command Understanding

**CIF425 Term Project — CP1 repository skeleton (27 November 2026)**

This project will fine-tune a Turkish DistilBERT model to classify short smart home commands and display simulated device actions in a small Streamlit web app. The target users are Turkish-speaking smart home users. **Current status: proposal only; no model has been trained yet.**

## Project Proposal
Read [PROPOSAL.md](PROPOSAL.md) for the problem statement, sources, licences, planned model, evaluation and application.

## Repository Structure
- `data/`: dataset retrieval and preparation scripts, small shareable sample (CP2)
- `notebooks/`: exploration and fine-tuning notebooks (CP2–CP3)
- `src/`: processing, training, baseline and evaluation code (CP2–final)
- `app/`: Streamlit application (final)
- `results/`: descriptive statistics, metrics and plots (CP2–final)
- `report/`: complete written report (final)

## Sources and Licences
- Amazon MASSIVE 1.1, Turkish (`tr-TR`) — CC BY 4.0: https://huggingface.co/datasets/AmazonScience/massive
- Turkish parquet mirror for loading compatibility (if used): https://huggingface.co/datasets/mrbesher/massive-tr
- DistilBERTurk — MIT: https://huggingface.co/dbmdz/distilbert-base-turkish-cased

## Requirements (planned)
Python 3.11. The exact dependency versions and working installation commands will be validated and pinned as implementation progresses. CPU inference is a design requirement. Model training is planned in Google Colab.

## How to Prepare Data, Train, Evaluate and Run
**Not yet implemented at CP1.** Commands, seed, actual training time and hardware details, model-weight URL, evaluation instructions, final result table and application screenshot will be added at their respective checkpoints. This README will be tested on a clean clone before final submission.

## Timeline
- [ ] CP1: proposal and repository skeleton — 2026-11-27 (mark done after pushing and inviting instructor)
- [ ] CP2: data preparation and statistics — 2026-12-04
- [ ] CP3: initial trained model and evaluation — 2026-12-11
- [ ] Final: working app, external evaluation, report — 2026-12-18

## AI Assistance and Third-party Credits
Planning and drafting support: OpenAI ChatGPT (project-idea discussion, CP1 proposal and starter text). The student is responsible for reviewing, understanding and implementing all project materials. Further AI assistance and external code will be credited here as they are used.

## Notes
This repository is private and individual. Do not store raw datasets, model weights, API keys, tokens or personal information in Git. The complete final reproducibility instructions are still pending.
