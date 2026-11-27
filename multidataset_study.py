"""Multi-dataset subject-scaling study.

How many training people does a deep model need before engineered features
catch up? Each model is trained on n people drawn at random from a dataset's
training pool (10 random subsets per n) and always tested on the same unseen
test people. Three public smartphone datasets: UCI HAR, WISDM, MotionSense.

Models
  deep      cnn       1D-CNN trained from scratch
            cnn_lstm  CNN-LSTM with attention pooling, from scratch
            cnn_ssl   1D-CNN whose encoder is first pre-trained without labels
                      (SimCLR-style contrastive learning) on all non-test windows
  classical lr, svm, rf, gb (gradient-boosted trees) on a generic hand-crafted
            feature set (same recipe on every dataset); on UCI HAR also lr561,
            svm561, gb561 on the official 561 features

Fair model selection: the same validation people serve every model. Deep models
use them for early stopping; the linear models use them to pick C.

    python multidataset_study.py                        # everything (~10 h on 2 CPU cores)
    python multidataset_study.py --datasets wisdm --repeats 2
    python multidataset_study.py --datasets motionsense --first-repeat 5 --threads 4   # one of several parallel jobs
    python multidataset_study.py --summarize-only
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.augment import augment_batch
from src.config import DEFAULT_MODEL_PARAMS, RESULTS_DIR, TUNING_DIR, TrainConfig
from src.engine import get_device, predict, save_json, set_seed, train_model
from src.models import build_model
from src import multidata as md

OUT = RESULTS_DIR / "multidataset"
DEEP = ["cnn", "cnn_lstm", "cnn_ssl"]
LABELS = {"cnn": "1D-CNN", "cnn_lstm": "CNN-LSTM", "cnn_ssl": "1D-CNN + self-sup.",
          "lr": "Logistic reg. (generic feat.)", "svm": "Linear SVM (generic feat.)",
          "rf": "Random forest (generic feat.)", "lr561": "Logistic reg. (561 feat.)",
          "svm561": "Linear SVM (561 feat.)"}
MAX_EPOCHS, PATIENCE = 40, 10


def hyper(family):
    params, train = dict(DEFAULT_MODEL_PARAMS[family]), {}
    path = TUNING_DIR / "best_params.json"
    if path.exists() and (best := json.loads(path.read_text()).get(family)):
        params.update(best["model_params"]); train.update(best["train_params"])
    return params, train


def scores(y_true, y_pred, classes):
    f1s = f1_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1s.mean()),
            "per_class_f1": {c: float(f) for c, f in zip(classes, f1s)},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist()}


# ---------------------------------------------------------------------------
# Data for one dataset
# ---------------------------------------------------------------------------
def prepare(name):
    X, y, s, meta = md.load(name)
    test, val, pool = md.split_subjects(name, s, meta)
    nontest = ~np.isin(s, test)
    # Per-channel z-score from all non-test windows (labels are not used).
    mean = X[nontest].mean(axis=(0, 2), keepdims=True)
    std = X[nontest].std(axis=(0, 2), keepdims=True) + 1e-8
    Xn = ((X - mean) / std).astype(np.float32)
    feats = {"generic": md.handcrafted(name, X)}
    if name == "ucihar":
        from src.data import get_root, load_features
        a = load_features(get_root(), "train")[0]; b = load_features(get_root(), "test")[0]
        feats["561"] = np.concatenate([a, b]).astype(np.float32)
    return {"name": name, "X": Xn, "y": y, "s": s, "test": test, "val": val, "pool": pool,
            "feats": feats, "classes": md.DATASETS[name]["classes"], "meta": meta}


# ---------------------------------------------------------------------------
# Self-supervised pre-training (SimCLR-style, NT-Xent loss)
# ---------------------------------------------------------------------------
def _view(x):
    x = augment_batch(x, scale=0.2, jitter=0.1, max_shift=x.shape[-1] // 8)
    B, C, T = x.shape                                   # random time mask (1/8 of the window)
    L = T // 8
    start = torch.randint(0, T - L, (B, 1), device=x.device)
    mask = (torch.arange(T, device=x.device)[None] >= start) & (torch.arange(T, device=x.device)[None] < start + L)
    return x.masked_fill(mask[:, None, :], 0.0)


def pretrain_encoder(d, device, epochs=30, batch=256, temp=0.2):
    path = OUT / "ssl" / f"{d['name']}_encoder.pt"
    params, _ = hyper("cnn")
    if path.exists():
        return torch.load(path, map_location="cpu")
    set_seed(123)
    model = build_model("cnn", in_channels=d["X"].shape[1], **params).to(device)
    dim = model.head[-1].in_features
    proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 64)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-4)
    X = torch.from_numpy(d["X"][~np.isin(d["s"], d["test"])])
    gen = torch.Generator().manual_seed(123)
    t0, log = time.perf_counter(), []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X), generator=gen); tot = 0.0
        for i in range(0, len(X) - batch + 1, batch):
            xb = X[perm[i:i + batch]].to(device)
            z = F.normalize(proj(model.embed(torch.cat([_view(xb), _view(xb)]))), dim=1)
            sim = z @ z.T / temp
            sim.fill_diagonal_(-1e9)
            n = len(xb)
            target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(device)
            loss = F.cross_entropy(sim, target)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        log.append(tot / max(1, len(X) // batch))
    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("head")}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    save_json({"loss": log, "seconds": time.perf_counter() - t0, "windows": len(X)},
              path.with_suffix(".json"))
    print(f"[{d['name']}] self-supervised pre-training: {len(X)} windows, loss {log[0]:.3f} -> "
          f"{log[-1]:.3f}, {time.perf_counter() - t0:.0f}s", flush=True)
    return state


# ---------------------------------------------------------------------------
def run_deep(d, model_name, n, r, subj, device, ssl_state):
    path = OUT / "runs" / d["name"] / f"{model_name}_n{n}_r{r}.json"
    if path.exists():
        return
    family = "cnn_lstm" if model_name == "cnn_lstm" else "cnn"
    params, tp = hyper(family)
    cfg = TrainConfig(seed=r, epochs=MAX_EPOCHS, patience=PATIENCE, **tp)
    tr, va, te = (np.isin(d["s"], subj), np.isin(d["s"], d["val"]), np.isin(d["s"], d["test"]))
    data = {"X_train": d["X"][tr], "y_train": d["y"][tr], "X_val": d["X"][va], "y_val": d["y"][va]}
    set_seed(r)
    model = build_model(family, in_channels=d["X"].shape[1], n_classes=len(d["classes"]), **params)
    if model_name == "cnn_ssl":
        model.load_state_dict(ssl_state, strict=False)
    hist, best_epoch, secs = train_model(model, data, cfg, device, verbose=False)
    pred = predict(model, d["X"][te], device).argmax(1)
    res = scores(d["y"][te], pred, d["classes"]) | {
        "model": model_name, "dataset": d["name"], "n": n, "repeat": r, "subjects": subj.tolist(),
        "n_train_windows": int(tr.sum()), "best_epoch": best_epoch,
        "epochs_run": len(hist["val_f1"]), "train_seconds": secs, "best_val_f1": max(hist["val_f1"])}
    save_json(res, path)
    pc = res["per_class_f1"]
    print(f"[{d['name']:11s}] {model_name:8s} n={n:2d} r={r} | F1 {res['f1_macro']:.4f} | "
          f"sit {pc[md.SIT]:.3f} stand {pc[md.STAND]:.3f} | {secs:.0f}s", flush=True)


def _select(make, grid, Xtr, ytr, Xva, yva):
    best = None
    for c in grid:
        clf = make(c).fit(Xtr, ytr)
        f = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or f > best[0]:
            best = (f, c, clf)
    return best


def run_classical(d, n, r, subj):
    path = OUT / "runs" / d["name"] / f"classical_n{n}_r{r}.json"
    if path.exists():
        return
    tr, va, te = (np.isin(d["s"], subj), np.isin(d["s"], d["val"]), np.isin(d["s"], d["test"]))
    y = d["y"]
    out = {}
    for fname, F_ in d["feats"].items():
        sfx = "" if fname == "generic" else fname
        lr = _select(lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)),
                     [0.01, 0.1, 1, 10], F_[tr], y[tr], F_[va], y[va])
        svm = _select(lambda c: make_pipeline(StandardScaler(), LinearSVC(C=c, max_iter=20000)),
                      [0.001, 0.01, 0.1, 1], F_[tr], y[tr], F_[va], y[va])
        for key, (vf, c, clf) in (("lr" + sfx, lr), ("svm" + sfx, svm)):
            out[key] = scores(y[te], clf.predict(F_[te]), d["classes"]) | {"C": c, "val_f1": float(vf)}
        if fname == "generic":
            rf = RandomForestClassifier(n_estimators=300, random_state=r, n_jobs=-1).fit(F_[tr], y[tr])
            out["rf"] = scores(y[te], rf.predict(F_[te]), d["classes"])
    save_json(out | {"dataset": d["name"], "n": n, "repeat": r, "subjects": subj.tolist()}, path)
    print(f"[{d['name']:11s}] classical n={n:2d} r={r} | " +
          " ".join(f"{k} {v['f1_macro']:.4f}" for k, v in out.items()), flush=True)


def run_boosting(d, n, r, subj):
    """Gradient-boosted trees (scikit-learn defaults: 100 iterations, learning
    rate 0.1) on the same features. Added after the main run as a stronger
    non-linear classical baseline."""
    path = OUT / "runs" / d["name"] / f"boost_n{n}_r{r}.json"
    if path.exists():
        return
    tr, te = np.isin(d["s"], subj), np.isin(d["s"], d["test"])
    out = {}
    for fname, F_ in d["feats"].items():
        key = "gb" if fname == "generic" else "gb" + fname
        clf = HistGradientBoostingClassifier(random_state=r, early_stopping=False).fit(F_[tr], d["y"][tr])
        out[key] = scores(d["y"][te], clf.predict(F_[te]), d["classes"])
    save_json(out | {"dataset": d["name"], "n": n, "repeat": r, "subjects": subj.tolist()}, path)
    print(f"[{d['name']:11s}] boosting n={n:2d} r={r} | " +
          " ".join(f"{k} {v['f1_macro']:.4f}" for k, v in out.items()), flush=True)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(md.DATASETS))
    ap.add_argument("--repeats", type=int, default=10, help="run repeats first-repeat .. repeats-1")
    ap.add_argument("--first-repeat", type=int, default=0, help="lets several processes share the work")
    ap.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads for this process")
    ap.add_argument("--models", nargs="+", default=DEEP + ["classical", "boost"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    import sys
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles: never crash on ± or Δ
        sys.stdout.reconfigure(errors="replace")
    if not args.summarize_only:
        device = get_device(args.device)
        print(f"device: {device}", flush=True)
        if args.threads:
            torch.set_num_threads(args.threads)
        prepared = {n: prepare(n) for n in args.datasets}
        ssl = {n: pretrain_encoder(d, device) for n, d in prepared.items() if "cnn_ssl" in args.models}
        for d in prepared.values():
            print(f"[{d['name']}] {len(d['y'])} windows | test {d['test'].tolist()} | val {d['val'].tolist()} "
                  f"| pool {len(d['pool'])} | n {md.n_values(len(d['pool']))}", flush=True)
        for r in range(args.first_repeat, args.repeats):           # repeat-major order: full curves appear early
            for d in prepared.values():
                for n in md.n_values(len(d["pool"])):
                    subj = md.subset(d["pool"], n, r)
                    if "classical" in args.models:
                        run_classical(d, n, r, subj)
                    if "boost" in args.models:
                        run_boosting(d, n, r, subj)
                    for m in DEEP:
                        if m in args.models:
                            run_deep(d, m, n, r, subj, device, ssl.get(d["name"]))
    from multidataset_summary import summarize
    summarize()


if __name__ == "__main__":
    main()
