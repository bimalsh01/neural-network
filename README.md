# Human Activity Recognition Using Smartphone Sensor Data: A Comparative Study of CNN, LSTM, and Hybrid CNN-LSTM Models

**Course:** Deep Learning and Neural Networks — Term Project  
**Team:** Individual project  

## Introduction

Smartphones carry an accelerometer and a gyroscope, so they can recognise what a
person is doing (walking, climbing stairs, sitting, standing, lying down) without
extra hardware. This is useful for health and fitness monitoring, elderly care and
context-aware apps. This project trains three deep neural networks on raw
smartphone inertial signals from the public **UCI HAR** dataset and compares them
under identical conditions:

| Model | Idea |
|---|---|
| **1D-CNN** | Stacked 1-D convolutions learn local motion patterns; global average pooling summarises the window. |
| **LSTM** | A stacked LSTM reads the window step by step and models temporal order. |
| **CNN-LSTM** | Convolutions extract local features and shorten the sequence; an LSTM models their evolution; attention pooling weights the most informative time steps. |

The models are compared on accuracy, macro precision, recall and F1, Cohen's κ,
ROC-AUC, per-activity F1, McNemar significance tests, model size, CPU latency and
training time. The project also includes hyperparameter search, ablation studies
(data augmentation, attention pooling), classical baselines on the dataset's 561
hand-crafted features, explainability (gradient saliency, Grad-CAM, attention
weights, t-SNE), and a live demo.

## Dataset

UCI **Human Activity Recognition Using Smartphones** (Anguita et al., 2013):
30 volunteers, a Samsung Galaxy S II on the waist, 3-axis accelerometer and
gyroscope at 50 Hz, six activities, and 10,299 windows of 2.56 s (128 samples,
50 % overlap). This project uses the 9 raw inertial channels (body acceleration,
gyroscope and total acceleration, each x/y/z) as model input.

* Official subject-wise split: 21 training and 9 test volunteers.
* Validation: 5 of the 21 training volunteers are held out (fixed seed), so model
  selection never sees the test volunteers and never mixes windows from the same
  person across splits.
* Normalisation: per-channel z-score using training-set statistics only.

The scripts download the dataset automatically from
<https://archive.ics.uci.edu/dataset/240> into `data/` (git-ignored).

## Repository structure

```
├── run_all.py            # one command: tuning -> experiments -> baselines -> tables -> explainability
├── download_data.py      # fetch UCI HAR into ./data
├── tune.py               # random-search hyperparameter tuning (validation set only)
├── run_experiments.py    # train + evaluate all models over several seeds, ablations, tables, figures
├── baseline.py           # logistic regression / linear SVM / random forest on the 561 features
├── explain.py            # saliency, Grad-CAM, attention and t-SNE figures
├── demo.py               # live demo: replays a test volunteer and classifies each window
├── scaling_study.py      # pilot subject-scaling study with orientation-aware inputs (UCI HAR)
├── multidataset_study.py # subject-scaling study on UCI HAR, WISDM and MotionSense
├── multidataset_summary.py / multidataset_analysis.py  # tables, tests and figures for that study
├── requirements.txt
├── src/
│   ├── config.py         # paths, labels, default hyperparameters
│   ├── data.py           # download, loading, subject-wise split, normalisation
│   ├── augment.py        # scaling, jitter and time-shift augmentation
│   ├── models.py         # CNN1D, LSTMNet, CNNLSTM (+ attention pooling)
│   ├── engine.py         # training loop, early stopping, checkpoints
│   ├── metrics.py        # metrics, efficiency, McNemar test
│   ├── plots.py          # figures
│   ├── multidata.py      # WISDM / MotionSense loaders, subject splits, generic features
│   └── orientation.py    # gravity-direction inputs for the pilot study
└── results/              # created by the scripts
    ├── summary.md        # main results tables
    ├── figures/          # PNG figures (300 dpi)
    ├── runs/             # per-run histories, metrics and checkpoints
    └── tuning/           # hyperparameter search logs and best settings
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org>
first. The code picks CUDA, then Apple MPS, then the CPU automatically. The whole
pipeline also runs on a CPU.

## How to reproduce

One command runs everything (about 2 hours on a laptop CPU, much less on a GPU):

```bash
python run_all.py
python demo.py
```

Or step by step:

```bash
python download_data.py                 # 1. data (about 60 MB)
python tune.py                          # 2. hyperparameter search -> results/tuning/best_params.json
python run_experiments.py --ablation    # 3. 3 models x 3 seeds + ablations -> results/
python baseline.py                      # 4. classical baselines
python run_experiments.py --summarize-only   # 5. rebuild tables with the baselines included
python explain.py                       # 6. explainability figures
python demo.py                          # 7. live demo
```

`python run_all.py --quick` runs a 5-minute smoke test of every step. Finished
training runs are skipped when a script is restarted, so an interrupted
experiment resumes where it stopped. To retrain from scratch, delete `results/`
or pass `--overwrite` to `run_experiments.py`.

### Training setup (same for every model)

AdamW optimiser (learning rate 1e-3, weight decay 1e-4 by default, or the tuned
values), cross-entropy loss, batch size 64, ReduceLROnPlateau (×0.5 after 4
epochs without validation-loss improvement), gradient clipping at norm 1.0, up to
60 epochs with early stopping on validation macro-F1 (patience 12, best weights
restored), on-the-fly augmentation (per-channel scaling, Gaussian jitter, ±8-step
time shift), batch normalisation and dropout. Each configuration is trained with
seeds 0, 1 and 2, and results are reported as mean ± standard deviation.

## Results

After step 5, `results/summary.md` holds the tables (overall metrics, efficiency,
per-activity F1, McNemar tests, ablation, baselines). The main figures are:

| Figure | File |
|---|---|
| Learning curves (train vs validation) | `results/figures/learning_curves.png` |
| Confusion matrices | `results/figures/confusion_matrices.png` |
| Metric comparison | `results/figures/metric_comparison.png` |
| Per-activity F1 | `results/figures/per_class_f1.png` |
| Accuracy vs inference cost | `results/figures/efficiency_tradeoff.png` |
| Ablation | `results/figures/ablation.png` |
| Hyperparameter search | `results/figures/tuning_search.png` |
| Channel importance / saliency | `results/figures/channel_importance.png`, `saliency_by_class.png` |
| Grad-CAM | `results/figures/gradcam.png` |
| CNN-LSTM attention | `results/figures/attention.png` |
| t-SNE of learned features | `results/figures/tsne.png` |

## Extra study: subject scaling and orientation inputs

`python scaling_study.py` (about 3 hours on CPU) trains the CNN and CNN-LSTM on 2, 4, 8, 12 and 16 training volunteers (3 random subsets each) and compares them with the engineered-feature baselines. It also tests two orientation-aware inputs: `+G` adds the unit gravity direction as 3 extra channels, and `+F` adds 5 window-level orientation features (mean gravity vector, pitch, roll) through a small side branch. Results go to `results/scaling/` (`summary.md` and two figures).

Findings on UCI HAR:
- With 2–4 training volunteers the deep models match or beat the SVM on the 561 engineered features (1D-CNN 0.839 vs SVM 0.775 at n = 2). From 12 volunteers on, the engineered features win (SVM 0.949 vs CNN 0.914 at n = 16).
- The orientation inputs did not help: +G and +F changed macro-F1 by less than 0.01 on average (Wilcoxon p > 0.09) and did not reduce the sitting/standing confusion.

## Multi-dataset study (journal version)

`python multidataset_study.py` repeats the subject-scaling experiment on three public datasets: UCI HAR, WISDM v1.1 (19 people with all six activities) and MotionSense. WISDM and MotionSense download automatically from GitHub mirrors, and their MD5 checksums are verified.

- **Deep models:** 1D-CNN, CNN-LSTM, and a 1D-CNN pre-trained without labels (SimCLR-style) on all non-test windows.
- **Classical models:** logistic regression, linear SVM and random forest on one generic hand-crafted feature set, plus the official 561 features on UCI HAR.
- **Protocol:** 10 random training-people subsets per n, fixed unseen test people. The same validation people are used for early stopping (deep) and for choosing C (linear models).
- **Run time:** about 1–2 h on an NVIDIA GPU, about 10 h on 2 CPU cores. Finished runs are skipped, so the script can be stopped and restarted.
- **Output:** `results/multidataset/` (`summary.md` with confidence intervals, paired Wilcoxon tests and crossover estimates, plus figures). `python multidataset_summary.py` rebuilds the summary and `python multidataset_analysis.py` the learning-curve slopes, per-activity gaps and ranks.
- `--models boost` adds gradient-boosted trees (classical only, fast). Checksums of the data files are in `DATA_CHECKSUMS.md`.
- **Main finding:** no universal crossover. On UCI HAR the 1D-CNN leads with 2 training people and falls behind from 12; on WISDM deep models lead increasingly; on MotionSense feature-based models lead at every size.

## Demo

```bash
python demo.py --subject 9 --speed 2
```

The demo replays a test volunteer's recording window by window. It shows the raw
accelerometer and gyroscope signals and, for each of the three models, the class
probabilities, whether the prediction is correct, the inference time and the
running accuracy. `--save demo.gif` exports an animation for slides.

## References

1. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, "A public domain dataset for human activity recognition using smartphones," in *Proc. 21st Eur. Symp. Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)*, Bruges, Belgium, Apr. 2013.
2. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, "Human Activity Recognition Using Smartphones" [Dataset], UCI Machine Learning Repository, 2013, doi: 10.24432/C54S4K.
3. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
4. A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32*, 2019.
