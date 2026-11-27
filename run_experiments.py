"""Train and evaluate the 1D-CNN, LSTM and CNN-LSTM on UCI HAR.

Usage examples
--------------
    python run_experiments.py                     # 3 models x 3 seeds (+ tuned params if available)
    python run_experiments.py --ablation          # also: no-augmentation and last-state-pooling variants
    python run_experiments.py --quick             # 5-epoch smoke test, 1 seed
    python run_experiments.py --summarize-only    # rebuild tables/figures from saved runs

Every run writes to results/runs/<run_name>/:
    config.json   model + training hyperparameters
    history.json  per-epoch train/val loss, accuracy, macro-F1, learning rate, time
    metrics.json  test metrics, confusion matrix, efficiency, training time
    test_probs.npy  predicted class probabilities on the test set
    best.pt       checkpoint of the best validation epoch (used by explain.py and demo.py)

Runs that already have metrics.json are skipped, so an interrupted experiment can
simply be restarted. Use --overwrite to retrain.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import platform
import sys

import numpy as np
import torch

from src import plots
from src.config import (ACTIVITIES, DEFAULT_MODEL_PARAMS, FIG_DIR, MODEL_COLORS,
                        MODEL_LABELS, MODEL_NAMES, RESULTS_DIR, RUNS_DIR, TUNING_DIR,
                        TrainConfig)
from src.data import describe, prepare_data
from src.engine import (device_description, get_device, load_json, predict,
                        save_checkpoint, save_json, set_seed, train_model)
from src.metrics import classification_metrics, efficiency, mcnemar
from src.models import build_model, layer_summary

SUMMARY_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                   "f1_weighted", "kappa", "auc_macro_ovr", "params", "size_mb",
                   "cpu_latency_ms", "cpu_throughput_wps", "train_seconds",
                   "best_epoch", "epochs_run"]


# ---------------------------------------------------------------------------
# Experiment definition
# ---------------------------------------------------------------------------
def load_tuned():
    path = TUNING_DIR / "best_params.json"
    return load_json(path) if path.exists() else {}


def experiment_plan(models, seeds, use_tuned, ablation, base_cfg):
    """List of (run_name, variant, model_name, model_params, TrainConfig)."""
    tuned = load_tuned() if use_tuned else {}
    plan = []
    variants = [("main", {}, {})]
    if ablation:
        variants.append(("noaug", {}, {"augment": False}))
    for (variant, p_over, c_over), model, seed in itertools.product(variants, models, seeds):
        params = dict(DEFAULT_MODEL_PARAMS[model])
        cfg_kwargs = base_cfg.to_dict()
        if model in tuned:
            params.update(tuned[model]["model_params"])
            cfg_kwargs.update(tuned[model]["train_params"])
        params.update(p_over)
        cfg_kwargs.update(c_over)
        cfg_kwargs["seed"] = seed
        prefix = "" if variant == "main" else f"{variant}_"
        plan.append((f"{prefix}{model}_seed{seed}", variant, model, params,
                     TrainConfig(**cfg_kwargs)))
    if ablation and "cnn_lstm" in models:
        for seed in seeds:
            params = dict(DEFAULT_MODEL_PARAMS["cnn_lstm"])
            cfg_kwargs = base_cfg.to_dict()
            if "cnn_lstm" in tuned:
                params.update(tuned["cnn_lstm"]["model_params"])
                cfg_kwargs.update(tuned["cnn_lstm"]["train_params"])
            params["pooling"] = "last"
            cfg_kwargs["seed"] = seed
            plan.append((f"lastpool_cnn_lstm_seed{seed}", "lastpool", "cnn_lstm",
                         params, TrainConfig(**cfg_kwargs)))
    return plan


def run_one(run_name, variant, model_name, params, cfg, data, device, overwrite):
    out = RUNS_DIR / run_name
    if (out / "metrics.json").exists() and not overwrite:
        print(f"[skip] {run_name} (already done)")
        return
    print(f"\n=== {run_name} | {MODEL_LABELS[model_name]} | params {params} | "
          f"lr {cfg.lr} wd {cfg.weight_decay} bs {cfg.batch_size} aug {cfg.augment}")
    set_seed(cfg.seed)
    model = build_model(model_name, **params)
    history, best_epoch, seconds = train_model(model, data, cfg, device)

    # Test-set evaluation with the restored best-validation weights.
    probs = predict(model, data["X_test"], device)
    metrics = classification_metrics(data["y_test"], probs)
    metrics.update(efficiency(model))
    metrics.update({"train_seconds": seconds, "best_epoch": best_epoch,
                    "epochs_run": len(history["train_loss"]),
                    "device": device_description(device)})

    out.mkdir(parents=True, exist_ok=True)
    save_json({"run_name": run_name, "variant": variant, "model_name": model_name,
               "model_params": params, "train_config": cfg.to_dict()}, out / "config.json")
    save_json(history, out / "history.json")
    save_json(metrics, out / "metrics.json")
    np.save(out / "test_probs.npy", probs.astype(np.float32))
    save_checkpoint(out / "best.pt", model.cpu(), model_name, params, cfg, data)
    print(f"  -> test acc {metrics['accuracy']:.4f} | macro-F1 {metrics['f1_macro']:.4f} "
          f"| kappa {metrics['kappa']:.4f} | best epoch {best_epoch} | {seconds:.0f}s")


# ---------------------------------------------------------------------------
# Aggregation, tables and figures
# ---------------------------------------------------------------------------
def collect(variant):
    """{model_name: [ (config, metrics, history, probs), ... ]} for one variant."""
    runs = {}
    for d in sorted(RUNS_DIR.glob("*")):
        if not (d / "metrics.json").exists():
            continue
        cfg = load_json(d / "config.json")
        if cfg["variant"] != variant:
            continue
        runs.setdefault(cfg["model_name"], []).append(
            (cfg, load_json(d / "metrics.json"), load_json(d / "history.json"),
             np.load(d / "test_probs.npy")))
    return {m: runs[m] for m in MODEL_NAMES if m in runs}


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def summarize(data):
    main = collect("main")
    if not main:
        print("No finished runs to summarise.")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- mean +- std over seeds -------------------------------------------
    summary, per_class = {}, {}
    for model, runs in main.items():
        summary[model] = {m: mean_std([r[1][m] for r in runs]) for m in SUMMARY_METRICS}
        per_class[model] = {a: (float(np.mean([r[1]["per_class"][a]["f1"] for r in runs])),
                                float(np.std([r[1]["per_class"][a]["f1"] for r in runs],
                                             ddof=1)) if len(runs) > 1 else 0.0)
                            for a in ACTIVITIES}
    save_json({"summary": summary, "per_class_f1": per_class}, RESULTS_DIR / "summary.json")

    with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_seeds"] + [f"{m}_{s}" for m in SUMMARY_METRICS
                                            for s in ("mean", "std")])
        for model, s in summary.items():
            w.writerow([MODEL_LABELS[model], s["accuracy"]["n"]]
                       + [f"{s[m][k]:.6g}" for m in SUMMARY_METRICS for k in ("mean", "std")])

    def fmt(s, m, digits=4, scale=1.0):
        return f"{s[m]['mean'] * scale:.{digits}f} ± {s[m]['std'] * scale:.{digits}f}"

    lines = ["# Results summary (test set, mean ± std over seeds)", "",
             "| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | "
             "Cohen's κ | ROC-AUC (macro) |",
             "|---|---|---|---|---|---|---|"]
    for model, s in summary.items():
        lines.append(f"| {MODEL_LABELS[model]} | {fmt(s, 'accuracy')} | "
                     f"{fmt(s, 'precision_macro')} | {fmt(s, 'recall_macro')} | "
                     f"{fmt(s, 'f1_macro')} | {fmt(s, 'kappa')} | {fmt(s, 'auc_macro_ovr')} |")
    lines += ["", "| Model | Parameters | Size (MB) | CPU latency / window (ms) | "
              "Throughput (windows/s) | Training time (s) | Best epoch |",
              "|---|---|---|---|---|---|---|"]
    for model, s in summary.items():
        lines.append(f"| {MODEL_LABELS[model]} | {s['params']['mean']:,.0f} | "
                     f"{s['size_mb']['mean']:.2f} | {fmt(s, 'cpu_latency_ms', 2)} | "
                     f"{s['cpu_throughput_wps']['mean']:,.0f} | "
                     f"{fmt(s, 'train_seconds', 0)} | {fmt(s, 'best_epoch', 1)} |")
    lines += ["", "## Per-activity F1", "",
              "| Activity | " + " | ".join(MODEL_LABELS[m] for m in per_class) + " |",
              "|---|" + "---|" * len(per_class)]
    for a in ACTIVITIES:
        lines.append(f"| {a} | " + " | ".join(f"{per_class[m][a][0]:.4f} ± {per_class[m][a][1]:.4f}"
                                              for m in per_class) + " |")

    # ---- McNemar significance tests on the first seed -----------------------
    sig_rows = []
    first = {m: runs[0] for m, runs in main.items()}
    for a, b in itertools.combinations(first, 2):
        res = mcnemar(data["y_test"], first[a][3].argmax(1), first[b][3].argmax(1))
        sig_rows.append((MODEL_LABELS[a], MODEL_LABELS[b], res))
    if sig_rows:
        seed0 = first[next(iter(first))][0]["train_config"]["seed"]
        lines += ["", f"## McNemar tests (seed {seed0}, test set)", "",
                  "b = windows only model A gets right, c = windows only model B gets right.",
                  "", "| Model A | Model B | b | c | statistic | p-value |",
                  "|---|---|---|---|---|---|"]
        for a, b, r in sig_rows:
            lines.append(f"| {a} | {b} | {r['b']} | {r['c']} | {r['statistic']:.3f} | "
                         f"{r['p_value']:.4g} |")

    # ---- ablations ------------------------------------------------------------
    noaug, lastpool = collect("noaug"), collect("lastpool")
    ablation_rows = []
    if noaug or lastpool:
        lines += ["", "## Ablation (test macro-F1, mean ± std)", "",
                  "| Variant | Macro-F1 | Accuracy |", "|---|---|---|"]
        for model in main:
            ms = summary[model]
            ablation_rows.append((f"{MODEL_LABELS[model]} (full)", ms["f1_macro"]["mean"],
                                  ms["f1_macro"]["std"], MODEL_COLORS[model]))
            lines.append(f"| {MODEL_LABELS[model]} (full) | {fmt(ms, 'f1_macro')} | "
                         f"{fmt(ms, 'accuracy')} |")
            if model in noaug:
                s = {m: mean_std([r[1][m] for r in noaug[model]]) for m in ("f1_macro", "accuracy")}
                ablation_rows.append((f"{MODEL_LABELS[model]} without augmentation",
                                      s["f1_macro"]["mean"], s["f1_macro"]["std"], "0.65"))
                lines.append(f"| {MODEL_LABELS[model]} without augmentation | "
                             f"{fmt(s, 'f1_macro')} | {fmt(s, 'accuracy')} |")
            if model == "cnn_lstm" and model in lastpool:
                s = {m: mean_std([r[1][m] for r in lastpool[model]]) for m in ("f1_macro", "accuracy")}
                ablation_rows.append(("CNN-LSTM last-state pooling (no attention)",
                                      s["f1_macro"]["mean"], s["f1_macro"]["std"], "0.45"))
                lines.append(f"| CNN-LSTM last-state pooling (no attention) | "
                             f"{fmt(s, 'f1_macro')} | {fmt(s, 'accuracy')} |")

    baseline = RESULTS_DIR / "baseline.json"
    if baseline.exists():
        b = load_json(baseline)
        lines += ["", "## Classical baselines on the 561 hand-crafted features", "",
                  "| Model | Accuracy | F1 (macro) | Cohen's κ |", "|---|---|---|---|"]
        for name, m in b.items():
            lines.append(f"| {name} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | "
                         f"{m['kappa']:.4f} |")

    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))

    # ---- figures --------------------------------------------------------------
    plots.learning_curves({m: first[m][2] for m in first}, FIG_DIR / "learning_curves.png")
    plots.val_f1_overlay({m: first[m][2] for m in first}, FIG_DIR / "val_f1_overlay.png")
    plots.confusion_matrices({m: first[m][1]["confusion_matrix"] for m in first},
                             FIG_DIR / "confusion_matrices.png")
    plots.metric_comparison(summary, FIG_DIR / "metric_comparison.png")
    plots.per_class_f1(per_class, FIG_DIR / "per_class_f1.png")
    plots.efficiency_tradeoff(summary, FIG_DIR / "efficiency_tradeoff.png")
    if ablation_rows:
        plots.ablation_bars(ablation_rows, FIG_DIR / "ablation.png")
    print(f"\nTables: {RESULTS_DIR / 'summary.md'}\nFigures: {FIG_DIR}")


def write_environment(device):
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "training_device": device_description(device),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import sklearn
        import matplotlib
        info.update({"numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__})
    except ImportError:
        pass
    save_json(info, RESULTS_DIR / "environment.json")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs")
    ap.add_argument("--no-tuned", action="store_true",
                    help="ignore results/tuning/best_params.json and use the defaults")
    ap.add_argument("--ablation", action="store_true",
                    help="also train without augmentation and with last-state pooling")
    ap.add_argument("--quick", action="store_true", help="5 epochs, seed 0 only (smoke test)")
    ap.add_argument("--overwrite", action="store_true", help="retrain finished runs")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto)")
    ap.add_argument("--data-dir", default=None, help="folder that already holds UCI HAR")
    args = ap.parse_args()

    data = prepare_data(args.data_dir)
    print(describe(data))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json({"val_subjects": data["val_subjects"],
               "n_train": len(data["y_train"]), "n_val": len(data["y_val"]),
               "n_test": len(data["y_test"]),
               "train_subjects": sorted(set(data["s_train"].tolist())),
               "test_subjects": sorted(set(data["s_test"].tolist()))},
              RESULTS_DIR / "split_info.json")
    plots.class_distribution(data, FIG_DIR / "class_distribution.png")
    plots.example_windows(data["X_test_raw"], data["y_test"], FIG_DIR / "example_windows.png")

    if not args.summarize_only:
        device = get_device(args.device)
        print(f"Training device: {device_description(device)}")
        write_environment(device)
        base = TrainConfig()
        seeds = args.seeds
        if args.quick:
            base.epochs, seeds = 5, [0]
        if args.epochs:
            base.epochs = args.epochs
        plan = experiment_plan(args.models, seeds, not args.no_tuned, args.ablation, base)
        if args.epochs or args.quick:      # make the override win over tuned values
            for *_, cfg in plan:
                cfg.epochs = base.epochs
        # Architecture summaries for the report.
        text = []
        for m in args.models:
            params = next(p for _, v, name, p, _ in plan if name == m and v == "main")
            text.append(f"===== {MODEL_LABELS[m]} {params} =====\n"
                        f"{layer_summary(build_model(m, **params))}\n")
        (RESULTS_DIR / "model_summaries.txt").write_text("\n".join(text), encoding="utf-8")

        for run in plan:
            run_one(*run, data=data, device=device, overwrite=args.overwrite)

    summarize(data)


if __name__ == "__main__":
    main()
