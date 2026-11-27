"""Training loop, prediction, and checkpoint helpers shared by all scripts.

Training procedure (identical for every architecture, so the comparison is fair)
--------------------------------------------------------------------------------
* Loss: cross-entropy over the six activity classes.
* Optimiser: AdamW (Adam with decoupled weight decay = L2 regularisation).
* Learning-rate schedule: ReduceLROnPlateau halves the learning rate when the
  validation loss stops improving.
* Gradient clipping (max norm 1.0) prevents exploding gradients in the LSTMs.
* Early stopping: training stops when validation macro-F1 has not improved for
  ``patience`` epochs, and the weights from the best epoch are restored.
* Augmentation (scaling, jitter, time shift) is applied to training batches only.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .augment import augment_batch
from .config import TrainConfig
from .models import build_model


# ---------------------------------------------------------------------------
# Reproducibility and device selection
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def get_device(prefer: str | None = None) -> torch.device:
    """Use a CUDA GPU if available, then Apple-silicon MPS, else the CPU."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_description(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA GPU: {torch.cuda.get_device_name(device)}"
    if device.type == "mps":
        return "Apple MPS GPU"
    import platform
    return f"CPU: {platform.processor() or platform.machine()} ({torch.get_num_threads()} threads)"


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device, batch_size: int = 512):
    """Return softmax probabilities (N, 6) for an array of windows."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def _loss_and_probs(model, X, y, device, criterion, batch_size=512):
    model.eval()
    probs, total = [], 0.0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            yb = torch.from_numpy(y[i:i + batch_size]).to(device)
            logits = model(xb)
            total += criterion(logits, yb).item() * len(yb)
            probs.append(torch.softmax(logits, dim=1).cpu())
    return total / len(X), torch.cat(probs).numpy()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(model: nn.Module, data: dict, cfg: TrainConfig, device,
                log=print, verbose: bool = True):
    """Train ``model`` on data['X_train'] with early stopping on data['X_val'].

    Returns (history, best_epoch, train_seconds). The model is left holding the
    weights of the best validation epoch.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience)

    X_train = torch.from_numpy(data["X_train"])
    y_train = torch.from_numpy(data["y_train"])
    n = len(X_train)
    gen = torch.Generator().manual_seed(cfg.seed)   # reproducible batch order

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc",
                               "val_f1", "lr", "epoch_time")}
    best_f1, best_loss, best_epoch, best_state = -1.0, float("inf"), 0, None
    epochs_without_gain = 0
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen)
        run_loss, run_correct = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = X_train[idx].to(device), y_train[idx].to(device)
            if cfg.augment:
                xb = augment_batch(xb, n_noise=cfg.noise_channels)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            run_loss += loss.item() * len(yb)
            run_correct += (logits.argmax(1) == yb).sum().item()

        val_loss, val_probs = _loss_and_probs(model, data["X_val"], data["y_val"],
                                              device, criterion)
        val_pred = val_probs.argmax(1)
        val_acc = float((val_pred == data["y_val"]).mean())
        val_f1 = float(f1_score(data["y_val"], val_pred, average="macro"))
        scheduler.step(val_loss)

        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(run_correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["epoch_time"].append(time.perf_counter() - t0)

        improved = val_f1 > best_f1 + 1e-4 or (abs(val_f1 - best_f1) <= 1e-4
                                               and val_loss < best_loss)
        if improved:
            best_f1, best_loss, best_epoch = val_f1, val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1

        if verbose:
            log(f"  epoch {epoch:3d} | train loss {history['train_loss'][-1]:.4f} "
                f"acc {history['train_acc'][-1]:.4f} | val loss {val_loss:.4f} "
                f"acc {val_acc:.4f} F1 {val_f1:.4f} | lr {history['lr'][-1]:.1e} "
                f"| {history['epoch_time'][-1]:.1f}s{'  *' if improved else ''}")

        if epochs_without_gain >= cfg.patience:
            if verbose:
                log(f"  early stopping: no val F1 gain for {cfg.patience} epochs")
            break

    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    return history, best_epoch, train_seconds


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, model, model_name, model_params, cfg: TrainConfig, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model_name,
        "model_params": model_params,
        "train_config": cfg.to_dict(),
        "state_dict": model.state_dict(),
        "norm_mean": data["mean"],
        "norm_std": data["std"],
        "val_subjects": data["val_subjects"],
    }, path)


def load_checkpoint(path: Path, device="cpu"):
    """Rebuild a trained model from a checkpoint written by ``save_checkpoint``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt["model_params"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=2, default=default))


def load_json(path: Path):
    return json.loads(Path(path).read_text())
