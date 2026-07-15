"""Fit the frozen final recipe selected after robustness experiments.

This script performs no model selection. It fits the pre-declared 0.60 HGB /
0.40 random-forest recipe on all provided English and Hindi turns.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from eot_features import extract_rows
from train_model import SEED, model_factories


FINAL_MODEL_NAMES = ("hist_gb", "random_forest")
FINAL_WEIGHTS = (0.60, 0.40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--model_out", default="model_fixed_reproduction.pkl")
    args = parser.parse_args()

    matrices, labels = [], []
    feature_names = None
    for language in ("english", "hindi"):
        _, X, y, names = extract_rows(Path(args.data_root) / language, require_labels=True)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise RuntimeError("Language feature schemas differ")
        matrices.append(X)
        labels.append(y)
    X = np.vstack(matrices)
    y = np.concatenate(labels)

    factories = model_factories()
    models = []
    for name in FINAL_MODEL_NAMES:
        model = factories[name]()
        model.fit(X, y)
        models.append(model)
    artifact = {
        "version": 1,
        "feature_names": feature_names,
        "model_names": FINAL_MODEL_NAMES,
        "models": models,
        "weights": FINAL_WEIGHTS,
        "calibrator": None,
        "training_rows": len(y),
        "seed": SEED,
        "selection": "frozen_after_nested_and_repeated_grouped_cv",
    }
    with Path(args.model_out).open("wb") as handle:
        pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved frozen final recipe -> {args.model_out}")


if __name__ == "__main__":
    main()

