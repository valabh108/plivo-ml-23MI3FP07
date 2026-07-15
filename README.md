# Clean EOT Submission

This is the frozen, minimal submission snapshot. The deployed model and predictions are unchanged from the validated project.

## Required deliverables

- `SUMMARY.html`
- `predict.py`
- `predictions_english.csv`
- `predictions_hindi.csv`
- `RUNLOG.md`
- `NOTES.md`

## Inference dependencies

`predict.py` also requires `model.pkl` and `eot_features.py` in this directory.

Run inference with:

```bash
python predict.py --data_dir <language-folder> --out predictions.csv
```

The input folder must contain `labels.csv` and the referenced audio files. Ground-truth `label` values are not read or required during inference.

## Reproducibility evidence

- `train_final.py` fits the frozen 0.60 HGB / 0.40 random-forest recipe.
- `train_model.py` and `policy.py` reproduce grouped validation and official policy evaluation.
- `test_prefix_causality.py` verifies that changing future audio leaves every feature unchanged.
- `oof_predictions/` contains the honest deterministic held-out predictions.
- `analysis/` contains ablations, feature importance, the error queue, and safety-latency points.
- `nested_experiment/` contains only the compact nested/repeated validation reports, not caches or duplicate models.

The original development project remains preserved separately at `../eot_project`.
