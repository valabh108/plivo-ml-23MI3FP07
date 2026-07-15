"""Predict end-of-turn probability for every annotated pause.

Usage:
    python predict.py --data_dir <language-folder> --out predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
from pathlib import Path

# Avoid platform-specific physical-core probing in joblib. Prediction remains
# CPU-only and deterministic; existing user configuration takes precedence.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np

from eot_features import extract_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument("--model", default=str(Path(__file__).with_name("model.pkl")))
    args = parser.parse_args()

    with Path(args.model).open("rb") as handle:
        artifact = pickle.load(handle)
    rows, X, _, feature_names = extract_rows(args.data_dir, require_labels=False)
    if feature_names != artifact["feature_names"]:
        raise SystemExit("Feature schema does not match the trained model")

    for model in artifact["models"]:
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
    base = np.column_stack([model.predict_proba(X)[:, 1] for model in artifact["models"]])
    blended = base @ np.asarray(artifact["weights"], dtype=np.float64)
    if artifact.get("calibrator") is None:
        probabilities = blended
    else:
        probabilities = artifact["calibrator"].predict_proba(blended.reshape(-1, 1))[:, 1]

    with Path(args.out).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["turn_id", "pause_index", "p_eot"])
        writer.writeheader()
        for row, probability in zip(rows, probabilities):
            writer.writerow({
                "turn_id": row["turn_id"],
                "pause_index": row["pause_index"],
                "p_eot": f"{float(probability):.6f}",
            })
    print(f"wrote {len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
