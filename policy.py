"""Exact in-memory equivalent of the supplied operational scorer."""

from __future__ import annotations

import numpy as np


TIMEOUT_S = 1.6
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 3)
DELAYS = np.round(np.arange(0.10, 1.65, 0.05), 3)


def best_policy(rows, scores, budget: float = 0.05):
    best = None
    turn_ids = {row["turn_id"] for row in rows}
    for threshold in THRESHOLDS:
        for delay in DELAYS:
            cut_turns = set()
            latencies = []
            for row, probability in zip(rows, scores):
                fires = probability >= threshold
                if row["label"] == "hold":
                    pause_duration = float(row["pause_end"]) - float(row["pause_start"])
                    if fires and delay < pause_duration:
                        cut_turns.add(row["turn_id"])
                else:
                    latencies.append(delay if fires else TIMEOUT_S)
            cutoff = len(cut_turns) / max(1, len(turn_ids))
            latency = float(np.mean(latencies)) if latencies else TIMEOUT_S
            if cutoff <= budget and (best is None or latency < best["latency"]):
                best = {"latency": latency, "cutoff": cutoff, "threshold": threshold, "delay": delay}
    return best or {"latency": TIMEOUT_S, "cutoff": 0.0, "threshold": 1.0, "delay": TIMEOUT_S}


def rank_auc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

