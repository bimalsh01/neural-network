"""Orientation (gravity-direction) inputs for the orientation-aware model variants.

UCI HAR provides, for every window, the total acceleration and the estimated
body acceleration (total minus a 0.3 Hz low-pass gravity estimate). Their
difference is therefore the gravity estimate g(t) in the phone's frame. Its
direction tells how the phone is tilted, which is the cue that separates static
postures such as sitting and standing.

Two representations are derived:

* +G (channels): the unit gravity vector u(t) = g(t) / ||g(t)||, three extra
  input channels aligned in time with the raw signals (9 -> 12 channels).
* +F (features): five window-level summary features - the mean unit gravity
  vector (3) and the mean pitch and roll angles (2) - fused with the learned
  features just before the classifier.

Both are computed from the raw (un-normalised) windows and then z-scored with
statistics from the training pool only.
"""
from __future__ import annotations

import numpy as np

N_RAW = 9
N_G = 3
N_F = 5


def gravity_unit(X_raw: np.ndarray) -> np.ndarray:
    """(N, 9, T) raw windows -> (N, 3, T) unit gravity vectors."""
    g = X_raw[:, 6:9] - X_raw[:, 0:3]            # total_acc - body_acc = gravity estimate
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def summary_features(X_raw: np.ndarray) -> np.ndarray:
    """(N, 9, T) raw windows -> (N, 5): mean unit gravity (x, y, z), mean pitch, mean roll."""
    u = gravity_unit(X_raw)
    pitch = np.arctan2(u[:, 0], np.sqrt(u[:, 1] ** 2 + u[:, 2] ** 2))
    roll = np.arctan2(u[:, 1], u[:, 2])
    return np.concatenate([u.mean(axis=2), pitch.mean(axis=1, keepdims=True),
                           roll.mean(axis=1, keepdims=True)], axis=1).astype(np.float32)


def build_inputs(data: dict) -> dict:
    """Return {'base', 'G', 'F'} input variants for train/val/test (normalised)."""
    out = {"base": {s: data[f"X_{s}"] for s in ("train", "val", "test")}}
    # +G: unit gravity channels, z-scored per channel on the training pool.
    G = {s: gravity_unit(data[f"X_{s}_raw"]) for s in ("train", "val", "test")}
    mu = G["train"].mean(axis=(0, 2), keepdims=True)
    sd = G["train"].std(axis=(0, 2), keepdims=True) + 1e-8
    out["G"] = {s: np.concatenate([data[f"X_{s}"], (G[s] - mu) / sd], axis=1).astype(np.float32)
                for s in G}
    # +F: summary features repeated along time as constant channels (the fusion
    # model reads them back from time step 0), z-scored on the training pool.
    F = {s: summary_features(data[f"X_{s}_raw"]) for s in ("train", "val", "test")}
    fmu, fsd = F["train"].mean(0), F["train"].std(0) + 1e-8
    T = data["X_train"].shape[2]
    out["F"] = {s: np.concatenate([data[f"X_{s}"],
                                   np.repeat(((F[s] - fmu) / fsd)[:, :, None], T, axis=2)],
                                  axis=1).astype(np.float32) for s in F}
    out["F_raw"] = F                                # un-repeated, for the classical baselines
    return out
