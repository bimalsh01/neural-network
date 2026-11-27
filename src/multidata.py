"""Loaders, subject splits and hand-crafted features for the multi-dataset study.

Three public smartphone datasets, all with six activities that include SITTING
and STANDING:

* UCI HAR      (Anguita et al., 2013): 30 people, phone on the waist, 50 Hz,
                 9 channels (body acc, gyro, total acc), 128-sample windows.
* WISDM v1.1   (Kwapisz et al., 2011): 36 people (19 with all six activities kept), phone in the front pocket,
                 20 Hz, tri-axial accelerometer only, 64-sample windows (3.2 s).
* MotionSense  (Malekzadeh et al., 2019): 24 people, iPhone 6s in the front
                 pocket, 50 Hz, 9 channels built like UCI HAR (user acc, gyro,
                 user acc + gravity), 128-sample windows.

Every loader returns raw (un-normalised) windows X (N, C, T), labels y, subject
ids s, and metadata. Windows overlap by 50% and never cross a recording boundary.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np

from .config import ROOT

EXT = ROOT / "data" / "external"

DATASETS = {
    "ucihar": dict(label="UCI HAR", fs=50, window=128,
                   classes=["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]),
    "wisdm": dict(label="WISDM", fs=20, window=64,
                  classes=["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"]),
    "motionsense": dict(label="MotionSense", fs=50, window=128,
                        classes=["Downstairs", "Upstairs", "Walking", "Jogging", "Sitting", "Standing"]),
}
SIT, STAND = "Sitting", "Standing"

# Files are fetched automatically if missing. MD5 checksums of the copies used
# in the study; the WISDM file matches the 1,098,207 records documented by WISDM.
FILES = {
    "wisdm": (EXT / "wisdm" / "WISDM_ar_v1.1_raw.txt",
              "https://raw.githubusercontent.com/bartkowiaktomasz/har-wisdm-lstm-rnns/master/data/WISDM_ar_v1.1_raw.txt",
              "6804c402a6629887b3ec353bb45acc44"),
    "motionsense": (EXT / "motionsense" / "A_DeviceMotion_data.zip",
                    "https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip",
                    "a492ff3939dba743f2fba408a5fb7c32"),
}


def fetch(name: str) -> Path:
    """Return the local file for WISDM / MotionSense, downloading it if needed."""
    import hashlib
    import urllib.request
    path, url, md5 = FILES[name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} from {url} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != md5:
        print(f"WARNING: {path.name} checksum {digest} differs from the study copy {md5}")
    return path


def _windows(sig: np.ndarray, win: int, step: int) -> np.ndarray:
    """(T, C) -> (n_windows, C, win)."""
    if len(sig) < win:
        return np.empty((0, sig.shape[1], win), np.float32)
    idx = np.arange(0, len(sig) - win + 1, step)[:, None] + np.arange(win)
    return sig[idx].transpose(0, 2, 1).astype(np.float32)


# ---------------------------------------------------------------------------
def load_ucihar():
    from .data import get_root, load_all
    X_tr, y_tr, s_tr, X_te, y_te, s_te = load_all(get_root())
    X = np.concatenate([X_tr, X_te]).astype(np.float32)
    y = np.concatenate([y_tr, y_te])
    s = np.concatenate([s_tr, s_te])
    return X, y, s, {"official_test": sorted(np.unique(s_te).tolist())}


def load_wisdm(path: Path | None = None):
    path = Path(path or fetch("wisdm"))
    cls = {c: i for i, c in enumerate(DATASETS["wisdm"]["classes"])}
    users, acts, xyz = [], [], []
    rejected = 0
    for rec in re.split(r"[;\n]", path.read_text()):
        f = rec.strip().strip(",").split(",")
        if len(f) != 6 or not f[5]:
            continue
        # Parse every field first and append only when the whole record is valid,
        # so the user, label and acceleration arrays can never become misaligned.
        try:
            u, a = int(f[0]), cls[f[1]]
            v = [float(f[3]), float(f[4]), float(f[5])]
        except (ValueError, KeyError):
            rejected += 1
            continue
        users.append(u); acts.append(a); xyz.append(v)
    assert len(users) == len(acts) == len(xyz), "WISDM arrays are misaligned"
    if rejected:
        print(f"[wisdm] skipped {rejected} malformed records", flush=True)
    users, acts = np.array(users), np.array(acts)
    xyz = np.array(xyz, np.float32) / 9.81            # m/s^2 -> g
    # contiguous recordings = runs of identical (user, activity) in file order
    change = np.r_[True, (users[1:] != users[:-1]) | (acts[1:] != acts[:-1])]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(users)]
    win = DATASETS["wisdm"]["window"]
    Xs, ys, ss = [], [], []
    for a, b in zip(starts, ends):
        w = _windows(xyz[a:b], win, win // 2)
        Xs.append(w); ys += [acts[a]] * len(w); ss += [users[a]] * len(w)
    X, y, s = np.concatenate(Xs), np.array(ys), np.array(ss)
    # 17 of the 36 people never recorded some activities (mostly sitting and
    # standing). Keep only the 19 people with all six, so every training subset
    # and the test set contain every class.
    complete = [p for p in np.unique(s) if len(np.unique(y[s == p])) == 6]
    keep = np.isin(s, complete)
    return X[keep], y[keep], s[keep], {"raw_samples": int(len(users)), "rejected_records": rejected,
                                       "people_all": int(len(np.unique(s))), "people_kept": complete}


def load_motionsense(path: Path | None = None):
    path = Path(path or fetch("motionsense"))
    code = {"dws": 0, "ups": 1, "wlk": 2, "jog": 3, "sit": 4, "std": 5}
    win = DATASETS["motionsense"]["window"]
    Xs, ys, ss = [], [], []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m = re.search(r"/(\w{3})_\d+/sub_(\d+)\.csv$", name)
            if not m:
                continue
            arr = np.genfromtxt(io.BytesIO(z.read(name)), delimiter=",", skip_header=1)[:, 1:]
            grav, rot, uacc = arr[:, 3:6], arr[:, 6:9], arr[:, 9:12]
            sig = np.hstack([uacc, rot, uacc + grav])    # same layout as UCI HAR
            w = _windows(sig, win, win // 2)
            Xs.append(w); ys += [code[m.group(1)]] * len(w); ss += [int(m.group(2))] * len(w)
    return np.concatenate(Xs), np.array(ys), np.array(ss), {}


LOADERS = {"ucihar": load_ucihar, "wisdm": load_wisdm, "motionsense": load_motionsense}


def load(name: str):
    cache = EXT / f"{name}_windows.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["s"], d["meta"].item()
    X, y, s, meta = LOADERS[name]()
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Write to a private temporary file, then rename: safe when several jobs
    # build the same cache at once.
    import os
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, X=X, y=y, s=s, meta=np.array(meta, dtype=object))
    try:
        os.replace(tmp, cache)
    except OSError:
        tmp.unlink(missing_ok=True)
    return X, y, s, meta


# ---------------------------------------------------------------------------
def split_subjects(name: str, s: np.ndarray, meta: dict, seed: int = 42):
    """Fixed test / validation / training-pool subjects for one dataset.

    UCI HAR keeps its official 9 test people and the 5 validation people used in
    the main study. The other datasets hold out 30% of people for testing and 3
    (WISDM, 19 people) or 4 (MotionSense, 24 people) for validation; the rest
    form the training pool.
    """
    people = np.unique(s)
    rng = np.random.default_rng(seed)
    if name == "ucihar":
        from .data import choose_val_subjects
        test = np.array(meta["official_test"])
        rest = np.setdiff1d(people, test)
        val = choose_val_subjects(rest, 5, seed)
    else:
        test = np.sort(rng.choice(people, size=round(0.3 * len(people)), replace=False))
        rest = np.setdiff1d(people, test)
        val = np.sort(rng.choice(rest, size=3 if len(people) < 20 else 4, replace=False))
    pool = np.setdiff1d(rest, val)
    return test, val, pool


def n_values(pool_size: int):
    return [n for n in (2, 4, 8, 12, 16, 20) if n < pool_size - 1] + [pool_size]


def subset(pool, n, r):
    """Training people for (n, repeat r). The same rule as scaling_study.py."""
    if n >= len(pool):
        return np.sort(pool)
    rng = np.random.default_rng(1000 * n + r)
    return np.sort(rng.choice(pool, size=n, replace=False))


# ---------------------------------------------------------------------------
# Generic hand-crafted features (identical recipe for every dataset)
# ---------------------------------------------------------------------------
def _signals(name: str, X: np.ndarray):
    """Channels plus vector magnitudes: UCI/MotionSense 9 + 3, WISDM 3 + 1."""
    mags = [np.linalg.norm(X[:, i:i + 3], axis=1, keepdims=True) for i in range(0, X.shape[1], 3)]
    return np.concatenate([X] + mags, axis=1)


def _skew_kurt(x):
    m = x.mean(-1, keepdims=True); d = x - m
    v = (d ** 2).mean(-1) + 1e-12
    return (d ** 3).mean(-1) / v ** 1.5, (d ** 4).mean(-1) / v ** 2 - 3


def handcrafted(name: str, X: np.ndarray) -> np.ndarray:
    """20 statistical and spectral features per signal plus within-sensor axis
    correlations. Returns (N, F) float32."""
    fs = DATASETS[name]["fs"]
    S = _signals(name, X).astype(np.float64)            # (N, K, T)
    T = S.shape[-1]
    q25, med, q75 = np.percentile(S, [25, 50, 75], axis=-1)
    mean, std = S.mean(-1), S.std(-1)
    sk, ku = _skew_kurt(S)
    centred = S - mean[..., None]
    mcr = (np.diff(np.sign(centred), axis=-1) != 0).mean(-1)
    lag = max(1, fs // 4)                                # 0.25 s
    ac = (centred[..., :-lag] * centred[..., lag:]).mean(-1) / (std ** 2 + 1e-12)
    spec = np.abs(np.fft.rfft(centred, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(T, 1 / fs)
    p = spec / (spec.sum(-1, keepdims=True) + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum(-1) / np.log(p.shape[-1])
    dom = freqs[spec[..., 1:].argmax(-1) + 1]
    centroid = (p * freqs).sum(-1)
    edges = [0, 1, 3, 6, fs / 2 + 1e-9]
    bands = [(p * ((freqs >= a) & (freqs < b))).sum(-1) for a, b in zip(edges[:-1], edges[1:])]
    feats = [mean, std, S.min(-1), S.max(-1), med, q75 - q25,
             np.median(np.abs(centred), -1), sk, ku, (S ** 2).mean(-1), mcr, ac,
             dom, centroid, ent, *bands, np.abs(np.diff(S, axis=-1)).mean(-1)]
    out = np.concatenate([f.reshape(len(S), -1) for f in feats], axis=1)
    corr = []
    for g in range(0, X.shape[1], 3):                  # axis correlations per sensor
        Z = (X[:, g:g + 3] - X[:, g:g + 3].mean(-1, keepdims=True))
        Z = Z / (Z.std(-1, keepdims=True) + 1e-8)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            corr.append((Z[:, i] * Z[:, j]).mean(-1)[:, None])
    return np.nan_to_num(np.concatenate([out] + corr, axis=1)).astype(np.float32)
