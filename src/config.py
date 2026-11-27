"""Central configuration: paths, label names, and default hyperparameters.

Every script imports from here so that the same settings are used for
tuning, training, evaluation, explainability and the demo.
"""
from dataclasses import dataclass, asdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all relative to the repository root, so the repo can live anywhere)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"                  # raw dataset (git-ignored)
RESULTS_DIR = ROOT / "results"            # everything the experiments produce
RUNS_DIR = RESULTS_DIR / "runs"           # one sub-folder per (model, seed) run
FIG_DIR = RESULTS_DIR / "figures"         # report-ready figures (PNG, 300 dpi)
TUNING_DIR = RESULTS_DIR / "tuning"       # hyperparameter-search logs

# ---------------------------------------------------------------------------
# Dataset constants (UCI HAR, Anguita et al., 2013)
# ---------------------------------------------------------------------------
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
              "SITTING", "STANDING", "LAYING"]
ACTIVITIES_SHORT = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]

# The nine raw inertial channels, in the order they are stacked into a tensor.
# body_acc  = total acceleration minus gravity (0.3 Hz high-pass)  [g]
# body_gyro = angular velocity                                     [rad/s]
# total_acc = raw accelerometer signal, including gravity          [g]
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
N_CHANNELS = len(SIGNALS)   # 9
WINDOW = 128                # 2.56 s at 50 Hz
N_CLASSES = len(ACTIVITIES) # 6

MODEL_NAMES = ["cnn", "lstm", "cnn_lstm"]
MODEL_LABELS = {"cnn": "1D-CNN", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}

# Okabe-Ito colour-blind-safe colours, one per model, used in every figure.
MODEL_COLORS = {"cnn": "#0072B2", "lstm": "#E69F00", "cnn_lstm": "#009E73"}


@dataclass
class TrainConfig:
    """Optimisation settings shared by all three architectures."""
    epochs: int = 60            # upper bound; early stopping usually ends sooner
    batch_size: int = 64
    lr: float = 1e-3            # AdamW learning rate
    weight_decay: float = 1e-4  # decoupled L2 regularisation (AdamW)
    patience: int = 12          # early stopping: epochs without val macro-F1 gain
    lr_patience: int = 4        # ReduceLROnPlateau patience (on val loss)
    lr_factor: float = 0.5      # learning-rate decay factor
    grad_clip: float = 1.0      # max global gradient norm (stabilises LSTMs)
    augment: bool = True        # on-the-fly data augmentation for training batches
    label_smoothing: float = 0.0
    seed: int = 0
    noise_channels: int | None = None  # scale/jitter only the first k channels (None = all)

    def to_dict(self):
        return asdict(self)


# Default architecture hyperparameters. `tune.py` searches around these and
# `run_experiments.py --use-tuned` replaces them with the best ones found.
DEFAULT_MODEL_PARAMS = {
    "cnn": dict(channels=(64, 128, 128), kernels=(7, 5, 3), dropout=0.3),
    "lstm": dict(hidden=128, layers=2, bidirectional=False, dropout=0.3),
    "cnn_lstm": dict(channels=(64, 128), kernels=(5, 5), hidden=128, layers=1,
                     bidirectional=False, dropout=0.3, pooling="attention"),
}
