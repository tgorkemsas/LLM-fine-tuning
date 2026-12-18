---
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: dbmdz/distilbert-base-turkish-cased
datasets:
  - AmazonScience/massive
language:
  - tr
---

# Turkish Smart Home Light DistilBERTurk

This model classifies short Turkish commands for one simulated light. It was fine-tuned from [DistilBERTurk](https://huggingface.co/dbmdz/distilbert-base-turkish-cased) using the Turkish `tr-TR` portion of [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive).

The four labels are `iot_hue_lighton`, `iot_hue_lightoff`, `iot_hue_lightdim`, and `iot_hue_lightup`. The checkpoint was selected by validation macro F1 on the prepared official partitions.

## Evaluation

On the 70-example prepared MASSIVE test split, accuracy was 0.8286, macro precision 0.7305, macro recall 0.7703, and macro F1 0.7333. Per-class F1 was 0.4444 for lighton, 0.9286 for lightoff, 0.7200 for lightdim, and 0.8400 for lightup. Only three test examples were lighton. No independent external evaluation has been completed.

## Use

After downloading the repository, load its local directory with Transformers.

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="path/to/downloaded/model", device=-1)
print(classifier("Işığı biraz kıs", truncation=True, max_length=64))
```

Use NFC and whitespace normalization while preserving Turkish casing. Softmax scores are not calibrated confidence guarantees.

## Limitations and attribution

The training set has 265 examples and is imbalanced. The model can confuse switching on with increasing brightness and can assign unsupported commands to a supported label. It does not control physical devices. Translation and annotation differences in MASSIVE may affect evaluation.

The base model is released under [MIT](https://huggingface.co/dbmdz/distilbert-base-turkish-cased). MASSIVE is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and credited to Amazon Science and the dataset authors. The training data were filtered, normalized and deduplicated for this project.
