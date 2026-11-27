"""Model explainability and representation analysis for the trained models.

Produces four kinds of figures in results/figures/:

1. channel_importance.png / saliency_by_class.png
   Gradient x input saliency: how much each of the 9 sensor channels contributes
   to the predicted activity, overall and per activity.
2. gradcam.png
   1-D Grad-CAM on the last convolutional block of the CNN and the CNN-LSTM: which
   part of the 2.56 s window drove the decision.
3. attention.png
   Attention weights of the CNN-LSTM: which time steps the attention pooling
   emphasises for each activity.
4. tsne.png
   t-SNE projection of each model's penultimate-layer features: how well the
   learned representation separates the activities.

    python explain.py              # uses the seed-0 checkpoints
    python explain.py --seed 1
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

from src.config import (ACTIVITIES, ACTIVITIES_SHORT, FIG_DIR, MODEL_COLORS,
                        MODEL_LABELS, MODEL_NAMES, RESULTS_DIR, RUNS_DIR, SIGNALS)
from src.data import prepare_data
from src.engine import load_checkpoint, save_json

CLASS_COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def stratified_subset(y, per_class, seed=0):
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.where(y == k)[0], size=min(per_class, (y == k).sum()), replace=False)
           for k in range(len(ACTIVITIES))]
    return np.sort(np.concatenate(idx))


# ---------------------------------------------------------------------------
# Attribution methods
# ---------------------------------------------------------------------------
def saliency(model, X, y, batch=256):
    """|gradient x input| of the true-class logit, shape (N, 9, 128)."""
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).requires_grad_(True)
        t = torch.from_numpy(y[i:i + batch])
        model.zero_grad()
        model(x).gather(1, t[:, None]).sum().backward()
        out.append((x.grad * x).abs().detach().numpy())
    return np.concatenate(out)


def gradcam(model, X, y):
    """1-D Grad-CAM on ``model.cam_layer``; returns (N, 128) maps scaled to [0, 1]."""
    store = {}

    def fwd_hook(_m, _i, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = model.cam_layer.register_forward_hook(fwd_hook)
    x = torch.from_numpy(X)
    t = torch.from_numpy(y)
    model.zero_grad()
    model(x).gather(1, t[:, None]).sum().backward()
    handle.remove()
    act, grad = store["act"].detach(), store["grad"].detach()      # (N, C, T')
    weights = grad.mean(dim=2, keepdim=True)                       # channel importance
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))         # (N, 1, T')
    cam = F.interpolate(cam, size=X.shape[2], mode="linear", align_corners=False)[:, 0]
    cam = cam - cam.min(dim=1, keepdim=True).values
    cam = cam / (cam.max(dim=1, keepdim=True).values + 1e-8)
    return cam.numpy()


@torch.no_grad()
def embeddings(model, X, batch=512):
    return np.concatenate([model.embed(torch.from_numpy(X[i:i + batch])).numpy()
                           for i in range(0, len(X), batch)])


@torch.no_grad()
def attention_weights(model, X, batch=512):
    return np.concatenate([model.embed(torch.from_numpy(X[i:i + batch]),
                                       return_attention=True)[1].numpy()
                           for i in range(0, len(X), batch)])


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="which training seed's checkpoints")
    ap.add_argument("--per-class", type=int, default=250, help="test windows per class")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    data = prepare_data(args.data_dir)
    X, y, X_raw = data["X_test"], data["y_test"], data["X_test_raw"]
    sub = stratified_subset(y, args.per_class)
    Xs, ys = X[sub], y[sub]

    models = {}
    for name in MODEL_NAMES:
        path = RUNS_DIR / f"{name}_seed{args.seed}" / "best.pt"
        if path.exists():
            models[name], _ = load_checkpoint(path, "cpu")
    if not models:
        raise SystemExit("No checkpoints found - run run_experiments.py first.")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report = {}

    # ---- 1. channel importance (gradient x input) ---------------------------
    sal = {n: saliency(m, Xs, ys) for n, m in models.items()}
    fig, ax = plt.subplots(figsize=(7.5, 3))
    width = 0.8 / len(sal)
    xpos = np.arange(len(SIGNALS))
    for i, (n, s) in enumerate(sal.items()):
        imp = s.sum(axis=2).mean(axis=0)
        imp = imp / imp.sum()
        report[f"channel_importance_{n}"] = {s: round(float(v), 4) for s, v in zip(SIGNALS, imp)}
        ax.bar(xpos + (i - (len(sal) - 1) / 2) * width, imp, width,
               color=MODEL_COLORS[n], label=MODEL_LABELS[n])
    ax.set_xticks(xpos, SIGNALS, rotation=35, ha="right")
    ax.set_ylabel("Share of total saliency")
    ax.set_title("Which sensor channels drive the predictions (gradient × input)")
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "channel_importance.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sal), figsize=(4.2 * len(sal), 3.6), squeeze=False)
    for j, (n, s) in enumerate(sal.items()):
        mat = np.stack([s[ys == k].sum(axis=2).mean(axis=0) for k in range(len(ACTIVITIES))], 1)
        mat = mat / mat.sum(axis=0, keepdims=True)                  # per-class shares
        im = axes[0, j].imshow(mat, cmap="viridis", aspect="auto")
        axes[0, j].set_xticks(range(len(ACTIVITIES)), ACTIVITIES_SHORT, rotation=45)
        axes[0, j].set_yticks(range(len(SIGNALS)), SIGNALS if j == 0 else [])
        axes[0, j].set_title(MODEL_LABELS[n])
        fig.colorbar(im, ax=axes[0, j], fraction=0.046)
    fig.suptitle("Channel saliency share per activity (columns sum to 1)")
    fig.savefig(FIG_DIR / "saliency_by_class.png")
    plt.close(fig)

    # ---- 2. Grad-CAM on convolutional models --------------------------------
    cam_models = {n: m for n, m in models.items() if hasattr(m, "cam_layer")}
    if cam_models:
        examples = np.array([np.where(y == k)[0][len(np.where(y == k)[0]) // 3]
                             for k in range(len(ACTIVITIES))])
        t = np.arange(X.shape[2]) / 50.0
        from matplotlib.ticker import MaxNLocator
        fig, axes = plt.subplots(len(cam_models), len(ACTIVITIES),
                                 figsize=(15, 2.8 * len(cam_models)), squeeze=False,
                                 sharex=True, constrained_layout=True)
        fig.get_layout_engine().set(wspace=0.06, hspace=0.08)
        for r, (n, m) in enumerate(cam_models.items()):
            cams = gradcam(m, X[examples], y[examples])
            for k, i in enumerate(examples):
                ax = axes[r, k]
                mag = np.linalg.norm(X_raw[i, 0:3], axis=0)          # body-acc magnitude
                ax.plot(t, mag, color="k", lw=0.8)
                im = ax.imshow(cams[k][None, :], extent=[t[0], t[-1], 0, mag.max() * 1.05],
                               aspect="auto", cmap="Reds", alpha=0.55, vmin=0, vmax=1)
                ax.set_ylim(0, mag.max() * 1.05)
                ax.yaxis.set_major_locator(MaxNLocator(3))   # few, short tick labels
                ax.tick_params(labelsize=8)
                if r == 0:
                    ax.set_title(ACTIVITIES_SHORT[k])
                if k == 0:
                    ax.set_ylabel(f"{MODEL_LABELS[n]}\n|body acc| (g)")
                if r == len(cam_models) - 1:
                    ax.set_xlabel("Time (s)")
        cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
        cb.set_label("Grad-CAM importance (0 = none, 1 = highest)")
        fig.suptitle("1-D Grad-CAM (seed 0): black = body-acceleration magnitude (g), "
                     "red shading = Grad-CAM importance of the last convolutional block")
        fig.savefig(FIG_DIR / "gradcam.png")
        plt.close(fig)

    # ---- 3. attention weights of the CNN-LSTM --------------------------------
    att_model = models.get("cnn_lstm")
    if att_model is not None and getattr(att_model, "attention", None) is not None:
        w = attention_weights(att_model, Xs)                        # (N, T')
        steps = np.arange(w.shape[1]) * (X.shape[2] / w.shape[1]) / 50.0
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))
        for k in range(len(ACTIVITIES)):
            axes[0].plot(steps, w[ys == k].mean(0), color=CLASS_COLORS[k],
                         label=ACTIVITIES_SHORT[k])
        axes[0].axhline(1 / w.shape[1], color="0.5", ls=":", lw=0.8)
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Mean attention weight")
        axes[0].set_title("Average attention per activity (dotted = uniform)")
        axes[0].legend(frameon=False, ncol=3, fontsize=7)
        entropy = -(w * np.log(w + 1e-12)).sum(1) / np.log(w.shape[1])
        axes[1].boxplot([entropy[ys == k] for k in range(len(ACTIVITIES))],
                        tick_labels=ACTIVITIES_SHORT)
        axes[1].set_ylabel("Normalised attention entropy")
        axes[1].set_title("Focused (low) vs. spread-out (high) attention")
        fig.savefig(FIG_DIR / "attention.png")
        plt.close(fig)
        report["attention_entropy_by_class"] = {
            a: float(entropy[ys == k].mean()) for k, a in enumerate(ACTIVITIES)}

    # ---- 4. t-SNE of learned representations --------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), squeeze=False)
    for j, (n, m) in enumerate(models.items()):
        z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
            embeddings(m, Xs))
        for k in range(len(ACTIVITIES)):
            axes[0, j].scatter(z[ys == k, 0], z[ys == k, 1], s=4, color=CLASS_COLORS[k],
                               label=ACTIVITIES_SHORT[k])
        axes[0, j].set_title(MODEL_LABELS[n])
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
    axes[0, 0].legend(frameon=False, markerscale=3, fontsize=7)
    fig.suptitle("t-SNE of penultimate-layer features (test windows)")
    fig.savefig(FIG_DIR / "tsne.png")
    plt.close(fig)

    save_json(report, RESULTS_DIR / "explainability.json")
    print(f"Explainability figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
