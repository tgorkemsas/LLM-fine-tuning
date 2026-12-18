# Independent Turkish command collection

Collect original short Turkish commands for one virtual light from willing participants. Explain the four actions in neutral language and ask participants to phrase each action naturally. Aim for 20–30 distinct commands per class when feasible. Do not copy MASSIVE or the generated drafts. Avoid names, addresses, contact details, and other personal information. Do not record participant identities.

Use `collection_template.csv`. Assign non-identifying IDs such as `IND-001`. Record the intended action in `intent`, the original wording in `utt`, and `independent_collection` in `source`. Set `review_status` to `human_verified` after a human confirms each wording and label. Resolve ambiguous entries before freezing. Record the actual collection method, date, consent process and review procedure in a separate note without personal information.

The repository stores the human-reviewed synthetic set in `natural_turkish_candidates.csv` with its own `synthetic_external_manifest.json`. The independent set uses the collection template above and its own manifest.

Freeze each reviewed file before seeing model predictions. The freeze command records its SHA-256 and collection note. Keep the file and manifest together. Do not revise labels after evaluation. Store collected data in `data/external_test/private/` or outside the repository.

```powershell
python -m src.evaluate freeze --csv data/external_test/private/independent.csv --manifest data/external_test/private/independent.json --kind independent --collection-note "Describe the actual collection and review method here"
python -m src.evaluate external --csv data/external_test/private/independent.csv --manifest data/external_test/private/independent.json --output-dir data/external_test/private/results
```

For a synthetic set use `--kind synthetic` and a separate CSV and manifest. Results use a separate prefix. A manifest records the reviewer attestation and file hash.
