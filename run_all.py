"""Run the complete pipeline with one command.

    python run_all.py              # tuning -> experiments + ablations -> baselines -> tables -> explainability
    python run_all.py --skip-tune  # use existing (or default) hyperparameters
    python run_all.py --quick      # fast smoke test of every step (few epochs, 1 seed)

Every step can also be run on its own; see README.md. Finished training runs are
skipped, so the pipeline can be restarted after an interruption.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time


def step(title, args):
    print(f"\n{'=' * 78}\n>> {title}\n   {' '.join(args)}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, *args])
    if result.returncode != 0:
        sys.exit(f"Step failed: {title} (exit code {result.returncode})")
    print(f"<< {title} finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-dir", default=None, help="folder that already holds UCI HAR")
    args = ap.parse_args()
    data = ["--data-dir", args.data_dir] if args.data_dir else []

    start = time.perf_counter()
    step("Download / check dataset", ["download_data.py"] if not data else
         ["-c", f"from src.data import prepare_data, describe; print(describe(prepare_data({args.data_dir!r})))"])
    if not args.skip_tune:
        tune = ["tune.py", *data]
        if args.quick:
            tune += ["--trials", "2", "--epochs", "2", "--patience", "2"]
        step("Hyperparameter search (validation set only)", tune)
    exp = ["run_experiments.py", "--ablation", *data]
    if args.quick:
        exp += ["--seeds", "0", "--epochs", "2"]
    step("Train and evaluate all models (+ ablations)", exp)
    step("Classical baselines on 561 hand-crafted features", ["baseline.py", *data])
    step("Rebuild tables and figures (with baselines)",
         ["run_experiments.py", "--summarize-only", *data])
    step("Explainability figures", ["explain.py", *data])
    print(f"\nAll done in {(time.perf_counter() - start) / 60:.1f} min. "
          "See results/summary.md and results/figures/. Then run: python demo.py")


if __name__ == "__main__":
    main()
