"""Study A + B: how many people do deep models need, and do orientation inputs help?

Study A (subject scaling): every model is trained on n = 2, 4, 8, 12 or 16 of the
16 training volunteers (3 random subject subsets per n, which are also the 3
training seeds) and always evaluated on the same 9 unseen test volunteers. The
classical baselines are trained on exactly the same people, which shows where,
if anywhere, learned features catch up with engineered features.

Study B (orientation-aware inputs): each deep model is also trained with the
unit gravity direction as 3 extra input channels (+G), and the 1D-CNN also with
5 window-level orientation features fused before the classifier (+F).

Validation (early stopping) always uses the same 5 held-out volunteers.

    python scaling_study.py                       # full study (about 1-1.5 h on a CPU)
    python scaling_study.py --n 4 16 --repeats 1  # smaller run
    python scaling_study.py --summarize-only
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
from scipy.stats import wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import DEFAULT_MODEL_PARAMS, RESULTS_DIR, TUNING_DIR, TrainConfig
from src.data import load_features, prepare_data
from src.engine import get_device, predict, save_json, set_seed, train_model
from src.metrics import classification_metrics
from src.models import build_model
from src.orientation import N_F, N_G, N_RAW, build_inputs

OUT = RESULTS_DIR / "scaling"
N_VALUES = [2, 4, 8, 12, 16]

# variant name -> (model family for hyperparameters, builder name, input key, extra params)
VARIANTS = {
    "cnn":        ("cnn", "cnn", "base", {}),
    "cnn_g":      ("cnn", "cnn", "G", {"in_channels": N_RAW + N_G}),
    "cnn_f":      ("cnn", "cnn_fusion", "F", {"n_aux": N_F}),
    "cnn_lstm":   ("cnn_lstm", "cnn_lstm", "base", {}),
    "cnn_lstm_g": ("cnn_lstm", "cnn_lstm", "G", {"in_channels": N_RAW + N_G}),
}
LABELS = {"cnn": "1D-CNN", "cnn_g": "1D-CNN +G", "cnn_f": "1D-CNN +F", "cnn_lstm": "CNN-LSTM",
          "cnn_lstm_g": "CNN-LSTM +G", "svm": "Linear SVM (561 feat.)",
          "lr": "Logistic reg. (561 feat.)", "lr_orient": "Logistic reg. (5 orientation feat.)"}


def subset(pool, n, r):
    rng = np.random.default_rng(1000 * n + r)
    return np.sort(rng.choice(pool, size=n, replace=False))


def hyper(family):
    params, train = dict(DEFAULT_MODEL_PARAMS[family]), {}
    path = TUNING_DIR / "best_params.json"
    if path.exists():
        best = json.loads(path.read_text()).get(family)
        if best:
            params.update(best["model_params"])
            train.update(best["train_params"])
    return params, train


def slim(m):
    return {k: m[k] for k in ("accuracy", "f1_macro", "kappa", "precision_macro", "recall_macro")} | {
        "per_class_f1": {a: v["f1"] for a, v in m["per_class"].items()},
        "confusion_matrix": m["confusion_matrix"]}


def run_deep(variant, n, r, subj, data, inputs, device, epochs):
    path = OUT / "runs" / f"{variant}_n{n}_r{r}.json"
    if path.exists():
        return
    family, builder, key, extra = VARIANTS[variant]
    params, tp = hyper(family)
    params = {k: v for k, v in params.items() if not (builder == "cnn_fusion" and k == "pooling")}
    params.update(extra)
    noise = None if key == "base" else N_RAW
    cfg = TrainConfig(seed=r, noise_channels=noise, **tp)
    if epochs:
        cfg.epochs = epochs
    keep = np.isin(data["s_train"], subj)
    d = {"X_train": inputs[key]["train"][keep], "y_train": data["y_train"][keep],
         "X_val": inputs[key]["val"], "y_val": data["y_val"]}
    set_seed(r)
    model = build_model(builder, **params)
    hist, best_epoch, secs = train_model(model, d, cfg, device, verbose=False)
    m = classification_metrics(data["y_test"], predict(model, inputs[key]["test"], device))
    res = slim(m) | {"variant": variant, "n": n, "repeat": r, "subjects": subj.tolist(),
                     "n_train_windows": int(keep.sum()), "best_epoch": best_epoch,
                     "epochs_run": len(hist["train_loss"]), "train_seconds": secs,
                     "best_val_f1": max(hist["val_f1"])}
    save_json(res, path)
    print(f"{variant:11s} n={n:2d} r={r} | windows {keep.sum():5d} | test F1 {m['f1_macro']:.4f} "
          f"| sit {m['per_class']['SITTING']['f1']:.3f} stand {m['per_class']['STANDING']['f1']:.3f} "
          f"| {secs:.0f}s", flush=True)


def run_baselines(n, r, subj, data, inputs, feats):
    path = OUT / "runs" / f"baselines_n{n}_r{r}.json"
    if path.exists():
        return
    Xf_tr, yf_tr, sf_tr, Xf_te, yf_te = feats
    keep = np.isin(sf_tr, subj)
    models = {
        "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=10000), cv=3)),
    }
    out = {}
    for name, clf in models.items():
        clf.fit(Xf_tr[keep], yf_tr[keep])
        out[name] = slim(classification_metrics(yf_te, clf.predict_proba(Xf_te)))
    # Orientation-only diagnostic: how far do 5 gravity features alone get?
    Ftr, Fte = inputs["F_raw"]["train"], inputs["F_raw"]["test"]
    k2 = np.isin(data["s_train"], subj)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(Ftr[k2], data["y_train"][k2])
    out["lr_orient"] = slim(classification_metrics(data["y_test"], clf.predict_proba(Fte)))
    save_json(out | {"n": n, "repeat": r, "subjects": subj.tolist()}, path)
    print(f"baselines   n={n:2d} r={r} | SVM F1 {out['svm']['f1_macro']:.4f} | "
          f"LR {out['lr']['f1_macro']:.4f} | orient-LR {out['lr_orient']['f1_macro']:.4f}", flush=True)


# ---------------------------------------------------------------------------
def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {}
    for f in sorted((OUT / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        if f.name.startswith("baselines"):
            for k in ("svm", "lr", "lr_orient"):
                rows.setdefault(k, {}).setdefault(d["n"], {})[d["repeat"]] = d[k]
        else:
            rows.setdefault(d["variant"], {}).setdefault(d["n"], {})[d["repeat"]] = d
    order = [v for v in ["cnn", "cnn_g", "cnn_f", "cnn_lstm", "cnn_lstm_g", "svm", "lr", "lr_orient"] if v in rows]
    ns = sorted({n for v in rows for n in rows[v]})

    def stat(v, n, key):
        vals = [x[key] if key in x else (x["per_class_f1"]["SITTING"] + x["per_class_f1"]["STANDING"]) / 2
                for x in rows[v].get(n, {}).values()]
        return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)) if vals else None

    summary = {v: {n: {"f1": stat(v, n, "f1_macro"), "acc": stat(v, n, "accuracy"),
                       "sitstand": stat(v, n, "sitstand")} for n in ns} for v in order}
    lines = ["# Study A + B: subject scaling and orientation-aware inputs", "",
             "Test macro-F1 on the 9 unseen test volunteers, mean ± std over 3 subject subsets / seeds.", "",
             "| Model | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for v in order:
        cells = [f"{s['f1'][0]:.3f} ± {s['f1'][1]:.3f}" if (s := summary[v][n])["f1"] else "—" for n in ns]
        lines.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")
    lines += ["", "Mean F1 of SITTING and STANDING:", "",
              "| Model | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for v in order:
        cells = [f"{s['sitstand'][0]:.3f} ± {s['sitstand'][1]:.3f}" if (s := summary[v][n])["sitstand"] else "—" for n in ns]
        lines.append(f"| {LABELS[v]} | " + " | ".join(cells) + " |")

    # Paired comparisons over all (n, repeat) pairs: same people, same seed.
    lines += ["", "Paired comparisons over all (n, subset) pairs (Wilcoxon signed-rank, two-sided):", "",
              "| Comparison | pairs | mean Δ macro-F1 | wins | p | mean Δ sit/stand F1 |", "|---|---|---|---|---|---|"]
    paired = {}
    for a, b in [("cnn_g", "cnn"), ("cnn_f", "cnn"), ("cnn_lstm_g", "cnn_lstm"), ("cnn_g", "svm"), ("cnn", "svm")]:
        if a not in rows or b not in rows:
            continue
        da, ds = [], []
        for n in ns:
            for r in rows[a].get(n, {}):
                if r in rows[b].get(n, {}):
                    xa, xb = rows[a][n][r], rows[b][n][r]
                    da.append(xa["f1_macro"] - xb["f1_macro"])
                    ss = lambda x: (x["per_class_f1"]["SITTING"] + x["per_class_f1"]["STANDING"]) / 2
                    ds.append(ss(xa) - ss(xb))
        if len(da) >= 5:
            p = wilcoxon(da).pvalue
            paired[f"{a}-{b}"] = {"pairs": len(da), "mean_delta": float(np.mean(da)),
                                  "wins": int(np.sum(np.array(da) > 0)), "p": float(p),
                                  "mean_delta_sitstand": float(np.mean(ds))}
            lines.append(f"| {LABELS[a]} vs {LABELS[b]} | {len(da)} | {np.mean(da):+.4f} | "
                         f"{np.sum(np.array(da) > 0)}/{len(da)} | {p:.3g} | {np.mean(ds):+.4f} |")
    save_json({"summary": summary, "paired": paired}, OUT / "summary.json")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- figures ----
    style = {"cnn": ("#0072B2", "-", "o"), "cnn_g": ("#0072B2", "--", "s"), "cnn_f": ("#56B4E9", ":", "^"),
             "cnn_lstm": ("#009E73", "-", "o"), "cnn_lstm_g": ("#009E73", "--", "s"),
             "svm": ("#D55E00", "-", "D"), "lr": ("#E69F00", "-.", "D"), "lr_orient": ("0.5", ":", "x")}
    plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    for key, fname, ylabel, title in [
            ("f1", "scaling_macro_f1.png", "Test macro-F1", "Performance vs. number of training volunteers"),
            ("sitstand", "scaling_sit_stand.png", "Mean F1 of sitting and standing",
             "Static postures vs. number of training volunteers")]:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for v in order:
            pts = [(n, summary[v][n][key]) for n in ns if summary[v][n][key]]
            if not pts:
                continue
            c, ls, mk = style[v]
            ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts],
                        color=c, ls=ls, marker=mk, ms=4, capsize=2, lw=1.2, label=LABELS[v])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlabel("Number of training volunteers (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        fig.savefig(OUT / fname)
        plt.close(fig)
    print(f"Saved {OUT / 'summary.md'} and figures.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", nargs="+", type=int, default=N_VALUES)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    if not args.summarize_only:
        data = prepare_data(args.data_dir)
        inputs = build_inputs(data)
        Xf_tr, yf_tr, sf_tr = load_features(data["root"], "train")
        Xf_te, yf_te, _ = load_features(data["root"], "test")
        feats = (Xf_tr, yf_tr, sf_tr, Xf_te, yf_te)
        pool = np.unique(data["s_train"])
        device = get_device()
        (OUT / "runs").mkdir(parents=True, exist_ok=True)
        for n, r in itertools.product(args.n, range(args.repeats)):
            subj = subset(pool, n, r)
            run_baselines(n, r, subj, data, inputs, feats)
            for v in args.variants:
                run_deep(v, n, r, subj, data, inputs, device, args.epochs)
    summarize()


if __name__ == "__main__":
    main()
