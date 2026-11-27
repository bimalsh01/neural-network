"""Download, load, split and normalise the UCI HAR dataset.

Data flow
---------
1. ``download()`` fetches the official zip from the UCI repository and unpacks it
   (the archive contains a second, nested zip, which is unpacked too).
2. ``load_split()`` reads the nine raw inertial signals of one split into an
   array of shape (N, 9, 128): N windows x 9 channels x 128 time steps.
3. ``prepare_data()`` holds out whole *subjects* of the official training set as
   a validation set, computes per-channel z-score statistics on the remaining
   training windows only, and applies them to train / validation / test.

Why a subject-wise validation split? Consecutive windows overlap by 50 %, so a
random window-level split would put almost identical windows in both training
and validation and inflate the validation score. Splitting by person mirrors the
official subject-wise train/test split and measures generalisation to people the
model has never seen.
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .config import DATA_DIR, SIGNALS

UCI_URL = ("https://archive.ics.uci.edu/static/public/240/"
           "human+activity+recognition+using+smartphones.zip")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def find_dataset_root(base: Path) -> Path | None:
    """Return the folder that contains ``train/Inertial Signals``, or None."""
    base = Path(base)
    if not base.exists():
        return None
    for candidate in [base, *base.rglob("*")]:
        if candidate.is_dir() and (candidate / "train" / "Inertial Signals").is_dir():
            return candidate
    return None


def _progress(block_num, block_size, total_size):
    if total_size > 0:
        done = min(block_num * block_size, total_size)
        pct = 100 * done / total_size
        sys.stdout.write(f"\r  downloading... {pct:5.1f}% of {total_size / 1e6:.1f} MB")
        sys.stdout.flush()


def download(dest: Path = DATA_DIR, force: bool = False) -> Path:
    """Download and unpack UCI HAR into ``dest``; return the dataset root folder."""
    dest = Path(dest)
    root = find_dataset_root(dest)
    if root is not None and not force:
        return root

    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "uci_har.zip"
    print(f"Downloading UCI HAR from {UCI_URL}")
    urllib.request.urlretrieve(UCI_URL, zip_path, _progress)
    print()

    # Unpack the outer archive, then any nested archives, until the data appears.
    pending, seen = [zip_path], set()
    while pending:
        archive = pending.pop()
        seen.add(archive.resolve())
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
        if find_dataset_root(dest) is None:
            pending += [z for z in dest.rglob("*.zip")
                        if z.resolve() not in seen and z not in pending]
    macosx = dest / "__MACOSX"
    if macosx.exists():
        shutil.rmtree(macosx, ignore_errors=True)

    root = find_dataset_root(dest)
    if root is None:
        raise RuntimeError(
            "Download finished but 'train/Inertial Signals' was not found. "
            f"Unzip the dataset manually into {dest} and run again.")
    print(f"Dataset ready at: {root}")
    return root


def get_root(root: Path | None = None) -> Path:
    """Locate the dataset (downloading it on first use)."""
    if root is not None:
        found = find_dataset_root(Path(root))
        if found is None:
            raise FileNotFoundError(f"No UCI HAR dataset found under {root}")
        return found
    return download(DATA_DIR)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_split(root: Path, split: str):
    """Load one official split ('train' or 'test').

    Returns
    -------
    X : float32 array (N, 9, 128)  raw inertial windows
    y : int64 array (N,)           activity labels, 0..5
    subjects : int64 array (N,)    volunteer id, 1..30
    """
    sig_dir = Path(root) / split / "Inertial Signals"
    channels = [np.loadtxt(sig_dir / f"{name}_{split}.txt", dtype=np.float32)
                for name in SIGNALS]
    X = np.stack(channels, axis=1)                       # (N, 9, 128)
    y = np.loadtxt(Path(root) / split / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(Path(root) / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subjects


def load_features(root: Path, split: str):
    """Load the 561 hand-crafted features (used only by the classical baseline)."""
    X = np.loadtxt(Path(root) / split / f"X_{split}.txt", dtype=np.float32)
    y = np.loadtxt(Path(root) / split / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(Path(root) / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subjects


def _cache_path(root: Path) -> Path:
    return Path(root) / "inertial_cache.npz"


def load_all(root: Path):
    """Load both splits, caching them as one .npz so later runs start instantly."""
    cache = _cache_path(root)
    if cache.exists():
        d = np.load(cache)
        return (d["X_train"], d["y_train"], d["s_train"],
                d["X_test"], d["y_test"], d["s_test"])
    X_tr, y_tr, s_tr = load_split(root, "train")
    X_te, y_te, s_te = load_split(root, "test")
    np.savez_compressed(cache, X_train=X_tr, y_train=y_tr, s_train=s_tr,
                        X_test=X_te, y_test=y_te, s_test=s_te)
    return X_tr, y_tr, s_tr, X_te, y_te, s_te


# ---------------------------------------------------------------------------
# Splitting and normalisation
# ---------------------------------------------------------------------------
def choose_val_subjects(train_subjects: np.ndarray, n_val: int = 5, seed: int = 42):
    """Pick ``n_val`` training volunteers to hold out for validation (fixed seed)."""
    rng = np.random.default_rng(seed)
    unique = np.unique(train_subjects)
    return np.sort(rng.choice(unique, size=n_val, replace=False))


def prepare_data(root: Path | None = None, n_val_subjects: int = 5, split_seed: int = 42):
    """Return a dict with normalised train / val / test arrays and metadata.

    The validation subjects are fixed by ``split_seed`` (not by the training
    seed), so every model and every training seed sees exactly the same split.
    """
    root = get_root(root)
    X_tr, y_tr, s_tr, X_te, y_te, s_te = load_all(root)

    val_subj = choose_val_subjects(s_tr, n_val_subjects, split_seed)
    is_val = np.isin(s_tr, val_subj)

    X_train, y_train, s_train = X_tr[~is_val], y_tr[~is_val], s_tr[~is_val]
    X_val, y_val, s_val = X_tr[is_val], y_tr[is_val], s_tr[is_val]

    # Per-channel z-score, computed on the training windows only (no leakage).
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-8).astype(np.float32)

    def norm(a):
        return ((a - mean) / std).astype(np.float32)

    return {
        "X_train": norm(X_train), "y_train": y_train, "s_train": s_train,
        "X_val": norm(X_val), "y_val": y_val, "s_val": s_val,
        "X_test": norm(X_te), "y_test": y_te, "s_test": s_te,
        "X_test_raw": X_te,                 # un-normalised, for plots and the demo
        "X_train_raw": X_train, "X_val_raw": X_val,
        "mean": mean, "std": std,
        "val_subjects": val_subj.tolist(),
        "root": str(root),
    }


def describe(data: dict) -> str:
    """Human-readable summary of the split, for logs and the report."""
    from .config import ACTIVITIES
    lines = []
    for part in ("train", "val", "test"):
        y, s = data[f"y_{part}"], data[f"s_{part}"]
        counts = np.bincount(y, minlength=len(ACTIVITIES))
        lines.append(f"{part:5s}: {len(y):5d} windows, {len(np.unique(s)):2d} subjects | "
                     + ", ".join(f"{a[:6]}={c}" for a, c in zip(ACTIVITIES, counts)))
    lines.append(f"validation subjects: {data['val_subjects']}")
    return "\n".join(lines)
