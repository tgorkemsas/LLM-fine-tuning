# CIF425 Term Project Proposal

## Project Title
**Turkish Smart Home Light Control Using Fine-Tuned DistilBERT**

## 1. Problem and Motivation
Smart home interfaces often rely on buttons and menus, although users may prefer to give commands in natural Turkish. Expressions such as "Işığı kapat", "Lambayı söndür" and "Parlaklığı biraz azalt" describe operations in different ways. This project aims to recognize the intended light-control action from a short Turkish text command using a fine-tuned language model.

The goal is to build and evaluate an end-to-end intent classification system. The focus is **language understanding**, not connecting to physical smart home equipment.

## 2. Intended Users and Application
The application is intended for Turkish-speaking users who want to interact with smart home features through text. A **Streamlit web application** will accept a Turkish command, display the model's predicted intent, and update the state of **one simulated smart light**. For example, a light-off intent will switch the virtual light off, while a light-dimming intent will lower its brightness by a fixed step.

The initial scope is a small set of light-control intents (turn on, turn off, dim, and increase brightness), subject to checking dataset quality and class balance. The project will **not** extract room names or device identities, recognize speech, or control real hardware.

## 3. Data Source and Preparation
The primary source will be the Turkish (`tr-TR`) subset of **Amazon MASSIVE**, a multilingual natural language understanding dataset with annotated intent labels.

- Dataset: https://huggingface.co/datasets/AmazonScience/massive
- Licence: **Creative Commons Attribution 4.0 (CC BY 4.0)**

Relevant light-control intent classes (such as `iot_hue_lighton`, `iot_hue_lightoff`, `iot_hue_lightdim` and `iot_hue_lightup`) will be examined and selected. The dataset will be filtered, checked for missing values, normalized consistently, inspected for duplicates and label conflicts, and split into training, validation and test sets without identical normalized commands leaking across splits. The preparation process, class distribution, text lengths and before/after examples will be documented.

To test generalization beyond MASSIVE, an **independently prepared and manually labelled set of Turkish light-control commands** (approximately 80–120 examples, depending on class coverage) will be used only for final external evaluation, not for training or model selection. No personal information will be collected.

## 4. Model and Training
The planned model is **DistilBERTurk** (`dbmdz/distilbert-base-turkish-cased`), a pretrained Turkish **encoder** released under the **MIT licence**:
https://huggingface.co/dbmdz/distilbert-base-turkish-cased

It will be fine-tuned for multi-class text classification using Python, Hugging Face Transformers and PyTorch. Training will run in Google Colab if GPU resources are available. The random seed, hyperparameters, hardware, training duration and learning curves will be recorded. Trained weights will be published separately on the Hugging Face Hub to keep large files out of the private GitHub repository.

## 5. Evaluation
The fine-tuned model will be evaluated using **accuracy, macro F1-score, per-class precision/recall and a confusion matrix**. A **TF-IDF + Logistic Regression** classifier will serve as a baseline. The report will include misclassified examples and explanations of possible failure cases. Results on the independent external dataset will be compared with the held-out MASSIVE test set.

Application functionality will be tested separately by checking whether each predicted intent updates the virtual light's state as designed. **Physical device testing is not part of the project.**

## 6. Technologies and Limitations
- **Training and inference:** Python, PyTorch, Hugging Face Transformers, scikit-learn
- **Interface:** Streamlit; model inference designed to run on a normal laptop CPU
- **Output:** predicted intent and simulated light state (on/off and brightness)

The system supports only selected light-control commands. Unsupported or ambiguous commands may be classified incorrectly. These limitations and any observed errors will be documented. Dataset/model sources and AI assistance will be credited in the repository README. The project will be developed individually, and all code and results will be explainable during the oral defence.
