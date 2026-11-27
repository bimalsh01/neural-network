"""Report-ready figures (PNG, 300 dpi, colour-blind-safe palette)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only; the demo uses its own interactive backend
import matplotlib.pyplot as plt
import numpy as np

from .config import ACTIVITIES, ACTIVITIES_SHORT, MODEL_COLORS, MODEL_LABELS

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25,
})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------------------------
def class_distribution(data: dict, path):
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    width = 0.27
    x = np.arange(len(ACTIVITIES))
    for i, (part, color) in enumerate([("train", "#0072B2"), ("val", "#E69F00"),
                                       ("test", "#009E73")]):
        counts = np.bincount(data[f"y_{part}"], minlength=len(ACTIVITIES))
        ax.bar(x + (i - 1) * width, counts, width, label=part.capitalize(), color=color)
    ax.set_xticks(x, ACTIVITIES_SHORT)
    ax.set_ylabel("Windows")
    ax.set_title("Class distribution per split (subject-wise splits)")
    ax.legend(frameon=False, ncol=3)
    return _save(fig, path)


def example_windows(X_raw: np.ndarray, y: np.ndarray, path):
    """One raw window per activity: body acceleration and gyroscope."""
    fig, axes = plt.subplots(2, 6, figsize=(12, 4), sharex=True, sharey="row")
    t = np.arange(X_raw.shape[2]) / 50.0
    axis_colors = ["#0072B2", "#D55E00", "#009E73"]
    for k in range(len(ACTIVITIES)):
        i = np.where(y == k)[0][len(np.where(y == k)[0]) // 2]
        for a in range(3):
            axes[0, k].plot(t, X_raw[i, a], color=axis_colors[a], lw=0.9,
                            label="xyz"[a])
            axes[1, k].plot(t, X_raw[i, 3 + a], color=axis_colors[a], lw=0.9)
        axes[0, k].set_title(ACTIVITIES_SHORT[k])
        axes[1, k].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Body acc. (g)")
    axes[1, 0].set_ylabel("Gyroscope (rad/s)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Example 2.56 s windows from the UCI HAR test set")
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Training behaviour
# ---------------------------------------------------------------------------
def learning_curves(histories: dict, path, seed: int = 0):
    """Train vs validation loss and accuracy for each model (one seed).

    The dotted line marks the epoch with the best validation macro-F1 (the
    weights that early stopping restores); the triangle marks the epoch with
    the lowest validation loss, which is not necessarily the same epoch.
    """
    from matplotlib.lines import Line2D
    names = list(histories)
    fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 6.6),
                             squeeze=False)
    for j, name in enumerate(names):
        h = histories[name]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        c = MODEL_COLORS.get(name, "k")
        lo, best = int(np.argmin(h["val_loss"])), int(np.argmax(h["val_f1"]))
        axes[0, j].plot(ep, h["train_loss"], color=c, ls="--")
        axes[0, j].plot(ep, h["val_loss"], color=c)
        axes[0, j].plot(lo + 1, h["val_loss"][lo], marker="v", color="k", ms=7, ls="none")
        axes[0, j].set_title(f"{MODEL_LABELS.get(name, name)}, seed {seed}\n"
                             f"min. val. loss: epoch {lo + 1}; best val. F1: epoch {best + 1}",
                             fontsize=11)
        axes[1, j].plot(ep, h["train_acc"], color=c, ls="--")
        axes[1, j].plot(ep, h["val_acc"], color=c)
        axes[1, j].plot(ep, h["val_f1"], color="0.35", lw=1.0)
        for row in range(2):
            axes[row, j].axvline(best + 1, color="0.5", ls=":", lw=1.2)
            axes[row, j].tick_params(labelsize=10)
        axes[1, j].set_xlabel("Epoch", fontsize=11)
    axes[0, 0].set_ylabel("Cross-entropy loss", fontsize=11)
    axes[1, 0].set_ylabel("Accuracy / macro-F1", fontsize=11)
    handles = [Line2D([], [], color="0.2", ls="--", label="training (loss or accuracy)"),
               Line2D([], [], color="0.2", label="validation (loss or accuracy)"),
               Line2D([], [], color="0.35", lw=1.0, label="validation macro-F1"),
               Line2D([], [], color="k", marker="v", ls="none", label="lowest validation loss"),
               Line2D([], [], color="0.5", ls=":", label="best validation macro-F1 (weights restored)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return _save(fig, path)


def val_f1_overlay(histories: dict, path):
    fig, ax = plt.subplots(figsize=(5, 3))
    for name, h in histories.items():
        ax.plot(np.arange(1, len(h["val_f1"]) + 1), h["val_f1"],
                color=MODEL_COLORS.get(name, "k"), label=MODEL_LABELS.get(name, name))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Convergence speed")
    ax.legend(frameon=False)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Test-set results
# ---------------------------------------------------------------------------
def confusion_matrices(cms: dict, path):
    names = list(cms)
    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 4.0), squeeze=False,
                             gridspec_kw={"wspace": 0.12})
    for j, name in enumerate(names):
        cm = np.asarray(cms[name], dtype=float)
        norm = cm / cm.sum(1, keepdims=True)
        ax = axes[0, j]
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                if cm[r, c] > 0:
                    ax.text(c, r, f"{norm[r, c]:.2f}\n({int(cm[r, c])})", ha="center",
                            va="center", fontsize=6,
                            color="white" if norm[r, c] > 0.6 else "black")
        ax.set_xticks(range(len(ACTIVITIES)), ACTIVITIES_SHORT, rotation=45)
        # class names only on the first panel, so labels never touch the next matrix
        ax.set_yticks(range(len(ACTIVITIES)), ACTIVITIES_SHORT if j == 0 else [])
        ax.set_xlabel("Predicted")
        if j == 0:
            ax.set_ylabel("True")
        ax.set_title(MODEL_LABELS.get(name, name))
    fig.suptitle("Confusion matrices on the test set, normalised by true class (each row sums to 1; counts in brackets)")
    return _save(fig, path)


def metric_comparison(summary: dict, path):
    """Grouped bars: mean +- std over seeds for the main metrics."""
    metrics = [("accuracy", "Accuracy"), ("precision_macro", "Precision"),
               ("recall_macro", "Recall"), ("f1_macro", "Macro-F1"), ("kappa", "Kappa")]
    names = list(summary)
    x = np.arange(len(metrics))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, name in enumerate(names):
        means = [summary[name][m]["mean"] for m, _ in metrics]
        stds = [summary[name][m]["std"] for m, _ in metrics]
        ax.bar(x + (i - (len(names) - 1) / 2) * width, means, width, yerr=stds,
               capsize=2, color=MODEL_COLORS.get(name, "0.5"),
               label=MODEL_LABELS.get(name, name))
    lo = min(summary[n][m]["mean"] - summary[n][m]["std"] for n in names for m, _ in metrics)
    ax.set_ylim(max(0, lo - 0.03), 1.0)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylabel("Test score")
    ax.set_title("Test-set performance (mean ± std over seeds)", pad=22)
    ax.legend(frameon=False, ncol=len(names), loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    return _save(fig, path)


def per_class_f1(per_class: dict, path):
    """per_class[name][activity] = (mean, std)."""
    names = list(per_class)
    x = np.arange(len(ACTIVITIES))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, name in enumerate(names):
        means = [per_class[name][a][0] for a in ACTIVITIES]
        stds = [per_class[name][a][1] for a in ACTIVITIES]
        ax.bar(x + (i - (len(names) - 1) / 2) * width, means, width, yerr=stds,
               capsize=2, color=MODEL_COLORS.get(name, "0.5"),
               label=MODEL_LABELS.get(name, name))
    ax.set_xticks(x, ACTIVITIES_SHORT)
    lo = min(per_class[n][a][0] for n in names for a in ACTIVITIES)
    ax.set_ylim(max(0, lo - 0.08), 1.0)
    ax.set_ylabel("Test F1")
    ax.set_title("Per-activity F1 (mean ± std over seeds)", pad=22)
    ax.legend(frameon=False, ncol=len(names), loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    return _save(fig, path)


def efficiency_tradeoff(summary: dict, path):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for name, s in summary.items():
        ax.errorbar(s["cpu_latency_ms"]["mean"], s["f1_macro"]["mean"],
                    yerr=s["f1_macro"]["std"], fmt="o",
                    ms=4 + s["params"]["mean"] / 40000,
                    color=MODEL_COLORS.get(name, "k"), label=MODEL_LABELS.get(name, name))
        ax.annotate(f"{s['params']['mean'] / 1e3:.0f}k params",
                    (s["cpu_latency_ms"]["mean"], s["f1_macro"]["mean"]),
                    textcoords="offset points", xytext=(8, -3), fontsize=7)
    ax.set_xlabel("CPU latency per window (ms)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Accuracy vs. inference cost")
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def ablation_bars(rows: list, path):
    """rows: list of (label, mean_f1, std_f1, color)."""
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(rows) + 1))
    labels = [r[0] for r in rows][::-1]
    means = [r[1] for r in rows][::-1]
    stds = [r[2] for r in rows][::-1]
    colors = [r[3] for r in rows][::-1]
    ax.barh(labels, means, xerr=stds, color=colors, capsize=2)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.0015, i, f"{m:.4f}", va="center", fontsize=7)
    hi = max(m + s for m, s in zip(means, stds))
    ax.set_xlim(max(0, min(m - s for m, s in zip(means, stds)) - 0.01), min(1.0, hi + 0.012))
    ax.set_xlabel("Test macro-F1 (mean ± std over seeds)")
    ax.set_title("Ablation: effect of augmentation and attention pooling")
    return _save(fig, path)


def tuning_scatter(trials: dict, path):
    """trials[name] = list of validation macro-F1 values, one per configuration."""
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, (name, vals) in enumerate(trials.items()):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=18,
                   color=MODEL_COLORS.get(name, "k"), alpha=0.8)
        ax.scatter([i], [max(vals)], marker="*", s=120, color="k", zorder=3)
    ax.set_xticks(range(len(trials)), [MODEL_LABELS.get(n, n) for n in trials])
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Hyperparameter search (★ = selected configuration)")
    return _save(fig, path)
