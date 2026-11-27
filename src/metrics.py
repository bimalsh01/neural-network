"""Evaluation metrics, efficiency measurements, and significance testing.

Metrics reported for every model
--------------------------------
* Accuracy             - share of windows classified correctly.
* Macro precision      - average over classes of "of the windows predicted as
                         class k, how many really are k".
* Macro recall         - average over classes of "of the windows that are class
                         k, how many were found".
* Macro F1             - harmonic mean of precision and recall, averaged over
                         classes; the main model-selection metric because it
                         weights every activity equally.
* Weighted F1          - F1 averaged with class-frequency weights.
* Cohen's kappa        - agreement with the true labels corrected for chance.
* Macro ROC-AUC (OvR)  - threshold-free ranking quality of the probabilities.
* Efficiency           - trainable parameters, model size, single-window CPU
                         latency and batched throughput (relevant for running
                         on a phone).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from .config import ACTIVITIES, N_CHANNELS, WINDOW


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """All classification metrics for one model on one dataset split."""
    y_pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0,
                                                 labels=range(len(ACTIVITIES)))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "auc_macro_ovr": roc_auc_score(y_true, probs, multi_class="ovr", average="macro"),
        "per_class": {a: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])}
                      for i, a in enumerate(ACTIVITIES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=range(len(ACTIVITIES))).tolist(),
    }


def model_size_mb(model: torch.nn.Module) -> float:
    n_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    return n_bytes / 1e6


@torch.no_grad()
def efficiency(model: torch.nn.Module, n_runs: int = 200, batch: int = 256) -> dict:
    """Latency/throughput on the CPU (the setting closest to on-phone inference)."""
    model = model.to("cpu").eval()
    one = torch.randn(1, N_CHANNELS, WINDOW)
    many = torch.randn(batch, N_CHANNELS, WINDOW)
    for _ in range(20):                              # warm-up
        model(one)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(one)
    latency_ms = (time.perf_counter() - t0) / n_runs * 1000
    model(many)
    t0 = time.perf_counter()
    reps = 10
    for _ in range(reps):
        model(many)
    throughput = batch * reps / (time.perf_counter() - t0)
    return {
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "size_mb": model_size_mb(model),
        "cpu_latency_ms": latency_ms,
        "cpu_throughput_wps": throughput,      # windows per second, batch of 256
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar's test: do two models make significantly different errors?

    b = windows model A gets right and model B gets wrong, c = the reverse.
    Uses the exact binomial test when b + c < 25, otherwise the chi-square
    statistic with continuity correction.
    """
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "test": "none"}
    if b + c < 25:
        p = binomtest(b, b + c, 0.5).pvalue
        return {"b": b, "c": c, "statistic": float(b), "p_value": float(p), "test": "exact"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(stat),
            "p_value": float(chi2.sf(stat, 1)), "test": "chi2"}
