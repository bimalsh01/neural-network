"""Tables, paired statistics and figures for multidataset_study.py.

    python multidataset_summary.py

Statistics
* Each cell: mean over the random people subsets (repeats) with a 95% t-interval.
* Paired comparisons (deep model minus classical model) are made per dataset and
  per n, pairing runs that used exactly the same training people. We report the
  mean difference, its 95% t-interval, and a two-sided Wilcoxon signed-rank p;
  p values are Holm-corrected within each dataset and comparison.
* Crossover: the number of people where the mean paired difference changes sign,
  found by linear interpolation on log2(n). A 95% interval comes from 2,000
  bootstrap resamples of the repeats.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from src.config import RESULTS_DIR
from src import multidata as md

OUT = RESULTS_DIR / "multidataset"
DEEP = ["cnn", "cnn_lstm", "cnn_ssl"]
CLASSICAL = ["lr", "svm", "rf", "gb", "lr561", "svm561", "gb561"]
LABELS = {"cnn": "1D-CNN", "cnn_lstm": "CNN-LSTM", "cnn_ssl": "1D-CNN + self-sup.",
          "lr": "Logistic reg. (generic)", "svm": "Linear SVM (generic)",
          "rf": "Random forest (generic)", "gb": "Gradient boosting (generic)",
          "gb561": "Gradient boosting (561 UCI feat.)", "lr561": "Logistic reg. (561 UCI feat.)",
          "svm561": "Linear SVM (561 UCI feat.)"}
STYLE = {"cnn": ("#0072B2", "-", "o"), "cnn_lstm": ("#009E73", "-", "s"), "cnn_ssl": ("#56B4E9", "--", "^"),
         "lr": ("#E69F00", "-.", "D"), "svm": ("#D55E00", "-", "D"), "rf": ("#CC79A7", ":", "v"), "gb": ("#000000", "-", "P"), "gb561": ("#000000", ":", "+"),
         "lr561": ("#E69F00", ":", "x"), "svm561": ("#D55E00", ":", "x")}
PAIRS = [("cnn", "svm"), ("cnn", "lr"), ("cnn", "rf"), ("cnn", "gb"), ("cnn_lstm", "svm"), ("cnn_ssl", "svm"),
         ("cnn_ssl", "cnn"), ("cnn", "svm561")]


def load_runs():
    """rows[dataset][model][n][repeat] = result dict."""
    rows = {}
    for f in sorted((OUT / "runs").glob("*/*.json")):
        d = json.loads(f.read_text())
        ds = rows.setdefault(d["dataset"], {})
        if f.name.startswith(("classical", "boost")):
            for k in CLASSICAL:
                if k in d:
                    ds.setdefault(k, {}).setdefault(d["n"], {})[d["repeat"]] = d[k]
        else:
            ds.setdefault(d["model"], {}).setdefault(d["n"], {})[d["repeat"]] = d
    return rows


def sitstand(x):
    return (x["per_class_f1"][md.SIT] + x["per_class_f1"][md.STAND]) / 2


def ci(vals):
    vals = np.asarray(vals, float)
    m = float(vals.mean())
    if len(vals) < 2:
        return m, 0.0, len(vals)
    h = float(stats.t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals)))
    return m, h, len(vals)


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


def crossover(ns, deltas_by_n, n_boot=2000, seed=0):
    """First sign change of the mean paired delta (deep - classical) along n,
    interpolated on log2(n). Returns (point, lo, hi, fraction of bootstrap
    resamples that cross in the same direction, direction), where direction is
    "classical catches up" (+ to -) or "deep overtakes" (- to +). point is
    +inf if the deep model is ahead at every n and -inf if it is behind at every n."""
    x = np.log2(ns)

    def find(means):
        for i in range(len(ns) - 1):
            a, b = means[i], means[i + 1]
            if (a > 0 >= b) or (a <= 0 < b):
                t = a / (a - b)
                return float(2 ** (x[i] + (x[i + 1] - x[i]) * t)), ("classical catches up" if a > 0 else "deep overtakes")
        return (float("inf") if means[0] > 0 else float("-inf")), None
    point, direction = find([np.mean(deltas_by_n[n]) for n in ns])
    rng = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        p, dirn = find([np.mean(rng.choice(deltas_by_n[n], size=len(deltas_by_n[n]))) for n in ns])
        boots.append(p if (direction is not None and dirn == direction) else np.nan)
    boots = np.array(boots)
    frac = float(np.mean(np.isfinite(boots)))
    lo, hi = (np.nanpercentile(boots, [2.5, 97.5]) if frac > 0.5 else (np.nan, np.nan))
    return point, float(lo), float(hi), frac, direction


def summarize():
    rows = load_runs()
    if not rows:
        print("no runs yet"); return
    lines = ["# Multi-dataset subject-scaling study", "",
             "Test macro-F1 on fixed unseen test people; mean ± 95% CI half-width over random "
             "training-people subsets (k = number of subsets).", ""]
    out = {"cells": {}, "paired": {}, "crossover": {}}
    for ds in [d for d in md.DATASETS if d in rows]:
        R = rows[ds]
        models = [m for m in DEEP + CLASSICAL if m in R]
        ns = sorted({n for m in models for n in R[m]})
        lab = md.DATASETS[ds]["label"]
        for metric, title, fn in (("f1", "macro-F1", lambda x: x["f1_macro"]),
                                  ("sitstand", "mean F1 of Sitting and Standing", sitstand)):
            lines += [f"## {lab}: {title}", "",
                      "| Model | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
            for m in models:
                cells = []
                for n in ns:
                    v = [fn(x) for x in R[m].get(n, {}).values()]
                    if v:
                        mu, h, k = ci(v)
                        out["cells"].setdefault(ds, {}).setdefault(metric, {}).setdefault(m, {})[n] = [mu, h, k]
                        cells.append(f"{mu:.3f} ± {h:.3f} (k={k})")
                    else:
                        cells.append("—")
                lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
            lines.append("")

        lines += [f"## {lab}: paired differences in macro-F1 (same training people)", "",
                  "| Comparison | n | mean Δ | 95% CI | wins | Wilcoxon p (Holm) |", "|---|---|---|---|---|---|"]
        for a, b in PAIRS:
            if a not in R or b not in R:
                continue
            recs, ps, dmap = [], [], {}
            for n in ns:
                common = sorted(set(R[a].get(n, {})) & set(R[b].get(n, {})))
                if len(common) < 3:
                    continue
                dl = np.array([R[a][n][r]["f1_macro"] - R[b][n][r]["f1_macro"] for r in common])
                dmap[n] = dl
                p = stats.wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
                mu, h, k = ci(dl)
                recs.append([n, mu, h, int((dl > 0).sum()), k]); ps.append(p)
            if not recs:
                continue
            adj = holm(ps)
            for (n, mu, h, w, k), p, pa in zip(recs, ps, adj):
                out["paired"].setdefault(ds, {}).setdefault(f"{a}-{b}", {})[n] = {
                    "mean": mu, "ci": h, "wins": w, "k": k, "p": float(p), "p_holm": float(pa)}
                lines.append(f"| {LABELS[a]} − {LABELS[b]} | {n} | {mu:+.3f} | "
                             f"[{mu - h:+.3f}, {mu + h:+.3f}] | {w}/{k} | {p:.3g} ({pa:.3g}) |")
            if len(dmap) >= 2 and b in ("svm", "lr", "rf", "gb", "svm561"):
                nn_ = sorted(dmap)
                pt, lo, hi, frac, dirn = crossover(nn_, dmap)
                out["crossover"].setdefault(ds, {})[f"{a}-{b}"] = [pt, lo, hi, frac, dirn]
        lines.append("")

    lines += ["## Crossover: number of training people at which the mean paired difference changes sign", "",
              "(inf: deep model ahead at every n; −inf: deep model behind at every n)", "",
              "| Dataset | Comparison | crossover n | direction | 95% bootstrap interval |", "|---|---|---|---|---|"]
    for ds, cmp_ in out["crossover"].items():
        for k, (pt, lo, hi, frac, dirn) in cmp_.items():
            a, b = k.split("-")
            iv = f"[{lo:.1f}, {hi:.1f}]" if np.isfinite(lo) else f"not estimable ({frac:.0%} of resamples cross)"
            lines.append(f"| {md.DATASETS[ds]['label']} | {LABELS[a]} vs {LABELS[b]} | {pt:.1f} | {dirn or '—'} | {iv} |")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))
    figures(rows, out)


def figures(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    dss = [d for d in md.DATASETS if d in rows]
    for metric, ylabel, fname in (("f1", "Test macro-F1", "multidataset_macro_f1.png"),
                                  ("sitstand", "Mean F1, Sitting & Standing", "multidataset_sit_stand.png")):
        fig, axes = plt.subplots(1, len(dss), figsize=(3.0 * len(dss), 2.8), squeeze=False)
        for ax, ds in zip(axes[0], dss):
            cells = out["cells"].get(ds, {}).get(metric, {})
            for m, by_n in cells.items():
                ns = sorted(by_n, key=int)
                mu = np.array([by_n[n][0] for n in ns]); h = np.array([by_n[n][1] for n in ns])
                c, ls, mk = STYLE[m]
                x = [int(n) for n in ns]
                ax.plot(x, mu, ls, color=c, marker=mk, ms=3, lw=1.2, label=LABELS[m])
                ax.fill_between(x, mu - h, mu + h, color=c, alpha=0.12, lw=0)
            ax.set_xscale("log", base=2)
            xs = sorted({int(n) for by in cells.values() for n in by})
            ax.set_xticks(xs); ax.set_xticklabels(xs); ax.minorticks_off()
            ax.set_title(md.DATASETS[ds]["label"]); ax.set_xlabel("Labelled training people n (log scale)")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(ylabel)
        h, l = axes[0][0].get_legend_handles_labels()
        for ax in axes[0][1:]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / fname); plt.close(fig)

    # Paired difference CNN - SVM with CIs
    fig, axes = plt.subplots(1, len(dss), figsize=(3.0 * len(dss), 2.6), squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], dss):
        for key, m in (("cnn-svm", "cnn"), ("cnn_lstm-svm", "cnn_lstm"), ("cnn_ssl-svm", "cnn_ssl")):
            p = out["paired"].get(ds, {}).get(key)
            if not p:
                continue
            ns = sorted(p, key=int); x = [int(n) for n in ns]
            mu = np.array([p[n]["mean"] for n in ns]); h = np.array([p[n]["ci"] for n in ns])
            c, ls, mk = STYLE[m]
            ax.errorbar(x, mu, yerr=h, color=c, ls=ls, marker=mk, ms=3, lw=1.2, capsize=2,
                        label=f"{LABELS[m]} − SVM")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xscale("log", base=2); ax.minorticks_off()
        xs = sorted({int(n) for k in out["paired"].get(ds, {}).values() for n in k})
        ax.set_xticks(xs); ax.set_xticklabels(xs)
        ax.set_title(md.DATASETS[ds]["label"]); ax.set_xlabel("Labelled training people n (log scale)"); ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Δ macro-F1 vs linear SVM\n(> 0: deep model better)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "multidataset_delta_vs_svm.png"); plt.close(fig)
    print(f"Saved {OUT}/summary.md and figures.")


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    summarize()
