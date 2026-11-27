"""Random-search hyperparameter tuning on the validation set.

For each architecture, ``--trials`` configurations are sampled from the search
space below, each is trained once (seed 0, shorter schedule), and the
configuration with the highest *validation* macro-F1 is saved to
results/tuning/best_params.json. The test set is never used here, so the final
test scores in run_experiments.py remain an unbiased estimate.

    python tune.py                 # 8 trials per model, 30 epochs each
    python tune.py --trials 12     # wider search
    python tune.py --models cnn    # tune one model only
"""
from __future__ import annotations

import argparse
import csv
import random

from src import plots
from src.config import (DEFAULT_MODEL_PARAMS, FIG_DIR, MODEL_LABELS, MODEL_NAMES,
                        TUNING_DIR, TrainConfig)
from src.data import prepare_data
from src.engine import device_description, get_device, save_json, set_seed, train_model
from src.models import build_model, count_parameters

# Search space. Training settings are shared; architecture settings are per model.
TRAIN_SPACE = {
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [1e-4, 1e-3],
    "batch_size": [32, 64, 128],
}
MODEL_SPACE = {
    "cnn": {
        "channels": [(32, 64, 64), (64, 128, 128), (64, 128, 256)],
        "kernels": [(7, 5, 3), (5, 5, 5), (9, 7, 5)],
        "dropout": [0.2, 0.3, 0.5],
    },
    "lstm": {
        "hidden": [64, 128, 256],
        "layers": [1, 2, 3],
        "bidirectional": [False, True],
        "dropout": [0.2, 0.3, 0.5],
    },
    "cnn_lstm": {
        "channels": [(32, 64), (64, 128)],
        "kernels": [(5, 5), (7, 5)],
        "hidden": [64, 128],
        "layers": [1, 2],
        "bidirectional": [False, True],
        "dropout": [0.2, 0.3, 0.5],
    },
}


def sample_configs(model: str, n: int, seed: int = 0):
    """The default configuration first, then ``n - 1`` distinct random samples."""
    rng = random.Random(seed)
    base_train = {k: getattr(TrainConfig(), k) for k in TRAIN_SPACE}
    configs = [(dict(DEFAULT_MODEL_PARAMS[model]), base_train)]
    seen = {repr(configs[0])}
    attempts = 0
    while len(configs) < n and attempts < 1000:
        attempts += 1
        mp = dict(DEFAULT_MODEL_PARAMS[model])
        mp.update({k: rng.choice(v) for k, v in MODEL_SPACE[model].items()})
        tp = {k: rng.choice(v) for k, v in TRAIN_SPACE.items()}
        key = repr((mp, tp))
        if key not in seen:
            seen.add(key)
            configs.append((mp, tp))
    return configs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    data = prepare_data(args.data_dir)
    device = get_device(args.device)
    print(f"Tuning on {device_description(device)}")
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    best_path = TUNING_DIR / "best_params.json"
    best_all = {}
    if best_path.exists():
        import json
        best_all = json.loads(best_path.read_text())
    scores_for_plot = {}

    for model in args.models:
        rows = []
        for t, (mp, tp) in enumerate(sample_configs(model, args.trials)):
            cfg = TrainConfig(epochs=args.epochs, patience=args.patience, seed=0, **tp)
            set_seed(0)
            net = build_model(model, **mp)
            hist, best_epoch, secs = train_model(net, data, cfg, device, verbose=False)
            val_f1 = max(hist["val_f1"])
            rows.append({"trial": t, **{f"model.{k}": v for k, v in mp.items()},
                         **{f"train.{k}": v for k, v in tp.items()},
                         "params": count_parameters(net), "best_epoch": best_epoch,
                         "val_f1": round(val_f1, 5),
                         "val_acc": round(hist["val_acc"][best_epoch - 1], 5),
                         "seconds": round(secs, 1)})
            print(f"[{MODEL_LABELS[model]}] trial {t + 1}/{args.trials}: val F1 {val_f1:.4f} "
                  f"| {mp} | {tp} | {secs:.0f}s")

        with open(TUNING_DIR / f"{model}_trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        best = max(range(len(rows)), key=lambda i: rows[i]["val_f1"])
        mp, tp = sample_configs(model, args.trials)[best]
        best_all[model] = {"model_params": mp, "train_params": tp,
                           "val_f1": rows[best]["val_f1"], "trial": best}
        scores_for_plot[model] = [r["val_f1"] for r in rows]
        print(f"==> best {MODEL_LABELS[model]}: trial {best}, val F1 {rows[best]['val_f1']:.4f}")
        save_json(best_all, best_path)

    plots.tuning_scatter(scores_for_plot, FIG_DIR / "tuning_search.png")
    print(f"Saved {best_path}. run_experiments.py will now use these settings.")


if __name__ == "__main__":
    main()
