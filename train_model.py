"""Train and validate the multilingual end-of-turn ensemble on CPU."""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eot_features import extract_rows
from policy import best_policy


SEED = 20260715


def model_factories():
    return {
        "logistic": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.12, max_iter=3000, class_weight="balanced", random_state=SEED),
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=600,
            min_samples_leaf=4,
            max_features=0.55,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "hist_gb": lambda: HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=220,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            l2_regularization=1.5,
            random_state=SEED,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=600,
            min_samples_leaf=4,
            max_features=0.5,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def oof_predict(factory, X, y, groups, splits):
    result = np.zeros(len(y), dtype=np.float64)
    for train_index, valid_index in splits:
        model = factory()
        model.fit(X[train_index], y[train_index])
        result[valid_index] = model.predict_proba(X[valid_index])[:, 1]
    return result


def language_metrics(rows, y, probabilities, languages):
    metrics = {}
    for language in ("english", "hindi"):
        index = np.flatnonzero(languages == language)
        policy = best_policy([rows[i] for i in index], probabilities[index])
        metrics[language] = {
            **policy,
            "auc": float(roc_auc_score(y[index], probabilities[index])),
        }
    return metrics


def write_predictions(path, rows, probabilities):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["turn_id", "pause_index", "p_eot"])
        writer.writeheader()
        for row, probability in zip(rows, probabilities):
            writer.writerow({
                "turn_id": row["turn_id"],
                "pause_index": row["pause_index"],
                "p_eot": f"{float(probability):.6f}",
            })


def print_metrics(name, metrics):
    parts = []
    for language in ("english", "hindi"):
        value = metrics[language]
        parts.append(
            f"{language}: {value['latency']*1000:.0f}ms, "
            f"cut={value['cutoff']*100:.1f}%, AUC={value['auc']:.3f}"
        )
    print(f"{name:>18} | " + " | ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True, help="Folder containing english/ and hindi/")
    parser.add_argument("--model_out", default="model.pkl")
    parser.add_argument("--results_out", default="cv_results.csv")
    parser.add_argument("--oof_dir", default="oof_predictions")
    args = parser.parse_args()

    all_rows = []
    all_X = []
    all_y = []
    all_languages = []
    feature_names = None
    for language in ("english", "hindi"):
        rows, X, y, names = extract_rows(Path(args.data_root) / language, require_labels=True)
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise RuntimeError("Language feature schemas differ")
        all_rows.extend(rows)
        all_X.append(X)
        all_y.append(y)
        all_languages.extend([language] * len(rows))

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    languages = np.asarray(all_languages)
    groups = np.asarray([f"{language}:{row['turn_id']}" for language, row in zip(languages, all_rows)])
    splits = list(GroupKFold(n_splits=5).split(X, y, groups))

    factories = model_factories()
    candidate_oof = {}
    result_rows = []
    for name, factory in factories.items():
        probabilities = oof_predict(factory, X, y, groups, splits)
        candidate_oof[name] = probabilities
        metrics = language_metrics(all_rows, y, probabilities, languages)
        print_metrics(name, metrics)
        for language, values in metrics.items():
            result_rows.append({"model": name, "language": language, **values})

    # Select a stable convex blend using the assignment metric, weighted toward
    # Hindi because the handout says the hidden set is mostly Hindi. Integer
    # tenths keep this search small and discourage brittle weight estimates.
    best_blend = None
    for logistic_tenths in range(0, 5):
        for extra_tenths in range(0, 8):
            for hist_tenths in range(0, 8):
                forest_tenths = 10 - logistic_tenths - extra_tenths - hist_tenths
                if forest_tenths < 0:
                    continue
                weights = np.asarray(
                    [logistic_tenths, extra_tenths, hist_tenths, forest_tenths], dtype=float
                ) / 10.0
                if np.count_nonzero(weights) < 2:
                    continue
                probabilities = (
                    weights[0] * candidate_oof["logistic"]
                    + weights[1] * candidate_oof["extra_trees"]
                    + weights[2] * candidate_oof["hist_gb"]
                    + weights[3] * candidate_oof["random_forest"]
                )
                metrics = language_metrics(all_rows, y, probabilities, languages)
                objective = 0.25 * metrics["english"]["latency"] + 0.75 * metrics["hindi"]["latency"]
                # Prefer weight spread and higher AUC when the operational score ties.
                active = weights[weights > 0]
                tie_break = (-float(active.min()), -metrics["hindi"]["auc"])
                key = (round(objective, 8), *tie_break)
                if best_blend is None or key < best_blend[0]:
                    best_blend = (key, weights.tolist(), probabilities, metrics)

    _, weights, ensemble_oof, ensemble_metrics = best_blend
    print(
        f"selected weights logistic={weights[0]:.2f}, extra_trees={weights[1]:.2f}, "
        f"hist_gb={weights[2]:.2f}, random_forest={weights[3]:.2f}"
    )
    print_metrics("ensemble", ensemble_metrics)
    for language, values in ensemble_metrics.items():
        result_rows.append({"model": "ensemble", "language": language, **values})

    # Fit a single conservative sigmoid map on genuinely out-of-fold scores.
    # This affects probability interpretation but preserves ranking.
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    calibrator.fit(ensemble_oof.reshape(-1, 1), y)
    calibrated_oof = calibrator.predict_proba(ensemble_oof.reshape(-1, 1))[:, 1]
    calibrated_metrics = language_metrics(all_rows, y, calibrated_oof, languages)
    print_metrics("calibrated", calibrated_metrics)
    for language, values in calibrated_metrics.items():
        result_rows.append({"model": "calibrated_ensemble", "language": language, **values})

    all_selected_names = ("logistic", "extra_trees", "hist_gb", "random_forest")
    active = [(name, weight) for name, weight in zip(all_selected_names, weights) if weight > 0]
    selected_names = tuple(name for name, _ in active)
    active_weights = [float(weight) for _, weight in active]
    fitted_models = []
    for name in selected_names:
        model = factories[name]()
        model.fit(X, y)
        fitted_models.append(model)
    artifact = {
        "version": 1,
        "feature_names": feature_names,
        "model_names": selected_names,
        "models": fitted_models,
        "weights": active_weights,
        # The raw convex blend performed better at the scorer's coarse 0.05
        # threshold grid. It is already an average of probability estimators;
        # retain the sigmoid only as a documented diagnostic.
        "calibrator": None,
        "training_rows": len(y),
        "seed": SEED,
    }
    with Path(args.model_out).open("wb") as handle:
        pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with Path(args.results_out).open("w", newline="") as handle:
        fields = ["model", "language", "latency", "cutoff", "threshold", "delay", "auc"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)

    oof_dir = Path(args.oof_dir)
    oof_dir.mkdir(parents=True, exist_ok=True)
    for language in ("english", "hindi"):
        index = np.flatnonzero(languages == language)
        write_predictions(oof_dir / f"predictions_{language}.csv", [all_rows[i] for i in index], ensemble_oof[index])
    print(f"saved model to {args.model_out}")


if __name__ == "__main__":
    main()
