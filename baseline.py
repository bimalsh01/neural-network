"""Classical machine-learning baselines on the dataset's 561 hand-crafted features.

UCI HAR ships 561 time- and frequency-domain features computed by the dataset
authors from each window. Training standard classifiers on them shows how the
deep models, which learn their features from the raw signals, compare with
expert feature engineering.

    python baseline.py
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from src.config import RESULTS_DIR
from src.data import choose_val_subjects, get_root, load_features
from src.engine import save_json
from src.metrics import classification_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    root = get_root(args.data_dir)
    X_tr, y_tr, s_tr = load_features(root, "train")
    X_te, y_te, _ = load_features(root, "test")
    # Same training subjects as the deep models (validation subjects removed),
    # so all models learn from exactly the same people.
    keep = ~np.isin(s_tr, choose_val_subjects(s_tr))
    X_tr, y_tr = X_tr[keep], y_tr[keep]
    print(f"Training on {keep.sum()} windows from {len(np.unique(s_tr[keep]))} subjects")

    models = {
        "Logistic regression (561 features)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        # Calibration turns SVM decision scores into probabilities (needed for ROC-AUC).
        "Linear SVM (561 features)": make_pipeline(
            StandardScaler(), CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=10000), cv=3)),
        "Random forest (561 features)": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=0),
    }
    results = {}
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        m = classification_metrics(y_te, probs)
        m["train_seconds"] = time.perf_counter() - t0
        results[name] = m
        print(f"{name:40s} acc {m['accuracy']:.4f} | macro-F1 {m['f1_macro']:.4f} "
              f"| kappa {m['kappa']:.4f} | {m['train_seconds']:.1f}s")
    save_json(results, RESULTS_DIR / "baseline.json")
    print(f"Saved {RESULTS_DIR / 'baseline.json'} (included by run_experiments.py --summarize-only)")


if __name__ == "__main__":
    main()
