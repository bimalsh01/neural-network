"""Live demo: replay a test volunteer's recording and classify it window by window.

For each 2.56 s window the three trained models (1D-CNN, LSTM, CNN-LSTM) run
inference in real time. The screen shows the raw accelerometer and gyroscope
signals, each model's class probabilities, whether its prediction is correct,
its inference latency, and its running accuracy for this volunteer.

The volunteers shown here belong to the official test split, so none of the
models saw them during training.

    python demo.py                    # random test volunteer, 2x real time
    python demo.py --subject 9        # a specific volunteer (2,4,9,10,12,13,18,20,24)
    python demo.py --speed 4          # faster playback
    python demo.py --start 120        # start at window 120
    python demo.py --save demo.gif --frames 80   # export a GIF for the slides
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from src.config import ACTIVITIES_SHORT, MODEL_COLORS, MODEL_LABELS, MODEL_NAMES, RUNS_DIR
from src.data import prepare_data
from src.engine import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="which training seed's checkpoints")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed vs. real time")
    ap.add_argument("--start", type=int, default=0, help="first window to show")
    ap.add_argument("--save", default=None, help="write a GIF instead of showing a window")
    ap.add_argument("--frames", type=int, default=60, help="frames to save with --save")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    torch.set_num_threads(1)                 # single thread, like a phone core
    data = prepare_data(args.data_dir)
    subjects = sorted(set(data["s_test"].tolist()))
    subject = args.subject if args.subject is not None else int(np.random.choice(subjects))
    if subject not in subjects:
        raise SystemExit(f"Subject {subject} is not in the test set. Choose from {subjects}.")
    idx = np.where(data["s_test"] == subject)[0][args.start:]
    X, X_raw, y = data["X_test"][idx], data["X_test_raw"][idx], data["y_test"][idx]

    models = {}
    for name in MODEL_NAMES:
        path = RUNS_DIR / f"{name}_seed{args.seed}" / "best.pt"
        if path.exists():
            models[name], _ = load_checkpoint(path, "cpu")
    if not models:
        raise SystemExit("No trained models found. Run run_experiments.py first.")

    # ---- figure layout --------------------------------------------------------
    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 1 + len(models), width_ratios=[2.2] + [1] * len(models),
                          hspace=0.35, wspace=0.35, top=0.80, bottom=0.09)
    ax_acc, ax_gyr = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    t = np.arange(X.shape[2]) / 50.0
    axis_colors = ["#0072B2", "#D55E00", "#009E73"]
    acc_lines = [ax_acc.plot(t, np.zeros_like(t), color=c, lw=1, label=a)[0]
                 for c, a in zip(axis_colors, "xyz")]
    gyr_lines = [ax_gyr.plot(t, np.zeros_like(t), color=c, lw=1)[0] for c in axis_colors]
    ax_acc.set_ylim(np.percentile(X_raw[:, 0:3], [0.5, 99.5]) * 1.2)
    ax_gyr.set_ylim(np.percentile(X_raw[:, 3:6], [0.5, 99.5]) * 1.2)
    ax_acc.set_ylabel("Body acceleration (g)")
    ax_gyr.set_ylabel("Angular velocity (rad/s)")
    ax_gyr.set_xlabel("Time within window (s)")
    ax_acc.legend(loc="upper right", ncol=3, frameon=False)

    bar_axes, bars, titles = {}, {}, {}
    for j, name in enumerate(models):
        ax = fig.add_subplot(gs[:, 1 + j])
        bars[name] = ax.barh(range(len(ACTIVITIES_SHORT)), np.zeros(len(ACTIVITIES_SHORT)),
                             color="0.8")
        ax.set_yticks(range(len(ACTIVITIES_SHORT)), ACTIVITIES_SHORT if j == 0 else [])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        titles[name] = ax.set_title(MODEL_LABELS[name])
        bar_axes[name] = ax
    # outcome[name][window] = True/False. Keyed by window so that repeated draws of
    # the same frame (matplotlib redraws frame 0 at start-up) are not double-counted.
    outcome = {n: {} for n in models}
    header = fig.suptitle("", y=0.98)

    def update(frame):
        i = frame % len(X)
        for a in range(3):
            acc_lines[a].set_ydata(X_raw[i, a])
            gyr_lines[a].set_ydata(X_raw[i, 3 + a])
        x = torch.from_numpy(X[i:i + 1])
        for name, model in models.items():
            t0 = time.perf_counter()
            with torch.no_grad():
                p = torch.softmax(model(x), 1)[0].numpy()
            ms = (time.perf_counter() - t0) * 1000
            pred = int(p.argmax())
            ok = bool(pred == y[i])
            outcome[name][i] = ok
            running = np.mean(list(outcome[name].values()))
            for k, b in enumerate(bars[name]):
                b.set_width(p[k])
                b.set_color(MODEL_COLORS[name] if k == pred else "0.8")
                b.set_edgecolor("k" if k == y[i] else "none")
                b.set_linewidth(1.5 if k == y[i] else 0)
            titles[name].set_text(
                f"{MODEL_LABELS[name]}\n{'✔' if ok else '✘'} {ACTIVITIES_SHORT[pred]}  "
                f"({ms:.1f} ms)\nrunning acc {running:.1%}")
            titles[name].set_color("#007A3D" if ok else "#C0392B")
        header.set_text(f"Test volunteer {subject}  |  window {args.start + i + 1}"
                        f"/{args.start + len(X)}  |  true activity: "
                        f"{ACTIVITIES_SHORT[y[i]].upper()}   (black outline = true class)")
        return []

    # Consecutive windows overlap by 50 %, so each new window is 1.28 s later.
    interval = 1280 / args.speed
    n_frames = min(args.frames, len(X)) if args.save else None
    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval,
                         blit=False, cache_frame_data=False)
    if args.save:
        anim.save(args.save, writer=PillowWriter(fps=max(1, int(1000 / interval))))
        print(f"Saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
