"""Extra analyses for the multi-dataset study (run after multidataset_summary.py).

    python multidataset_analysis.py

Writes results/multidataset/analysis.json and two figures:
* learning-curve slopes: macro-F1 gained per doubling of training people, from a
  least-squares fit of F1 on log2(n); 95% interval from 2,000 bootstrap
  resamples of the repeats at each n;
* per-activity gap at the largest n: F1 of each deep model minus F1 of the best
  classical model, per class;
* average rank of every method over all (dataset, n) cells (1 = best);
* dataset characteristics.
"""
from __future__ import annotations

import json

import numpy as np

from src import multidata as md
from multidataset_summary import CLASSICAL, DEEP, LABELS, OUT, load_runs

GENERIC = [m for m in CLASSICAL if not m.endswith("561")]


def slope(ns, vals_by_n, n_boot=2000, seed=0):
    x = np.log2(ns)
    fit = lambda means: np.polyfit(x, means, 1)[0]
    point = fit([np.mean(vals_by_n[n]) for n in ns])
    rng = np.random.default_rng(seed)
    boots = [fit([np.mean(rng.choice(vals_by_n[n], len(vals_by_n[n]))) for n in ns]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main():
    rows = load_runs()
    out = {"slopes": {}, "per_class_gap": {}, "ranks": {}, "datasets": {}}

    # dataset characteristics
    for ds in md.DATASETS:
        X, y, s, meta = md.load(ds)
        test, val, pool = md.split_subjects(ds, s, meta)
        out["datasets"][ds] = {
            "people": int(len(np.unique(s))), "windows": int(len(y)), "channels": int(X.shape[1]),
            "window_samples": int(X.shape[2]), "fs": md.DATASETS[ds]["fs"],
            "window_seconds": X.shape[2] / md.DATASETS[ds]["fs"],
            "test": len(test), "val": len(val), "pool": len(pool),
            "class_counts": np.bincount(y).tolist(), "classes": md.DATASETS[ds]["classes"],
            "n_values": md.n_values(len(pool)),
            "features_generic": int(md.handcrafted(ds, X[:2]).shape[1])}
        if ds == "wisdm":
            out["datasets"][ds]["people_all"] = meta.get("people_all")

    # learning-curve slopes
    for ds, R in rows.items():
        for m in DEEP + GENERIC + ["svm561", "lr561", "gb561"]:
            if m not in R:
                continue
            ns = sorted(R[m])
            out["slopes"].setdefault(ds, {})[m] = slope(ns, {n: [x["f1_macro"] for x in R[m][n].values()] for n in ns})

    # per-class gap at the largest n
    for ds, R in rows.items():
        nmax = max(R["cnn"])
        classes = md.DATASETS[ds]["classes"]
        mean_pc = lambda m: {c: float(np.mean([x["per_class_f1"][c] for x in R[m][nmax].values()])) for c in classes}
        best_cl = max(GENERIC, key=lambda m: np.mean([x["f1_macro"] for x in R[m][nmax].values()]) if m in R else -1)
        ref = mean_pc(best_cl)
        out["per_class_gap"][ds] = {"n": nmax, "best_classical": best_cl,
                                    "classical_f1": ref,
                                    "gaps": {m: {c: v - ref[c] for c, v in mean_pc(m).items()} for m in DEEP}}

    # average ranks over (dataset, n) cells, generic-feature methods + deep
    methods = DEEP + [m for m in GENERIC if all(m in R for R in rows.values())]
    cells = []
    for ds, R in rows.items():
        for n in sorted(R["cnn"]):
            means = [np.mean([x["f1_macro"] for x in R[m][n].values()]) for m in methods]
            order = np.argsort(np.argsort(-np.array(means))) + 1
            cells.append(order)
            out["ranks"].setdefault("cells", []).append({"dataset": ds, "n": n,
                                                          "rank": dict(zip(methods, order.tolist()))})
    out["ranks"]["average"] = dict(zip(methods, np.mean(cells, axis=0).round(2).tolist()))
    for ds in rows:
        cs = [c["rank"] for c in out["ranks"]["cells"] if c["dataset"] == ds]
        out["ranks"].setdefault("per_dataset", {})[ds] = {m: float(np.mean([c[m] for c in cs])) for m in methods}

    (OUT / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figures(out)
    print(json.dumps({k: out[k] for k in ("slopes", "ranks")}, indent=1)[:4000])


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    # slopes
    dss = [d for d in md.DATASETS if d in out["slopes"]]
    models = [m for m in DEEP + GENERIC if all(m in out["slopes"][d] for d in dss)]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    w = 0.8 / len(models)
    colors = {"cnn": "#0072B2", "cnn_lstm": "#009E73", "cnn_ssl": "#56B4E9", "lr": "#E69F00",
              "svm": "#D55E00", "rf": "#CC79A7", "gb": "#000000"}
    for i, m in enumerate(models):
        xs = np.arange(len(dss)) + (i - (len(models) - 1) / 2) * w
        p = np.array([out["slopes"][d][m] for d in dss])
        ax.bar(xs, p[:, 0], w * 0.9, color=colors.get(m, "0.5"), label=LABELS[m],
               yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], capsize=1.5, error_kw={"lw": 0.6})
    ax.set_xticks(range(len(dss))); ax.set_xticklabels([md.DATASETS[d]["label"] for d in dss])
    ax.set_ylabel("Macro-F1 gain per doubling\nof training people"); ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.savefig(OUT / "multidataset_slopes.png"); plt.close(fig)

    # per-class gap heatmaps: rows = activities, columns = deep models
    short = {"cnn": "CNN", "cnn_lstm": "CNN-\nLSTM", "cnn_ssl": "SSL-\nCNN"}
    fig, axes = plt.subplots(1, len(dss), figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.9})
    for ax, d in zip(axes, dss):
        g = out["per_class_gap"][d]
        classes = list(g["classical_f1"])
        M = np.array([[g["gaps"][m][c] for m in DEEP] for c in classes])
        im = ax.imshow(M, cmap="RdBu", vmin=-0.3, vmax=0.3, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, "0.00" if abs(M[i, j]) < 0.005 else f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.2 else "black")
        ax.set_xticks(range(len(DEEP))); ax.set_xticklabels([short[m] for m in DEEP], fontsize=6.3)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=6.8)
        ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(f"{md.DATASETS[d]['label']} (n = {g['n']})\nvs {LABELS[g['best_classical']].split(' (')[0].lower()}", fontsize=7.5)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.03)
    cb.set_label("Δ F1 (deep − classical)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    fig.savefig(OUT / "multidataset_per_class_gap.png"); plt.close(fig)


if __name__ == "__main__":
    main()
