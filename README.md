# CNN + Self-Attention on CIFAR-10

Does adding a self-attention block to a VGG-style CNN improve CIFAR-10 accuracy, and where in
the network does it help?

## Goal

Compare a baseline VGG-style CNN against the same network with a SAGAN-style spatial
self-attention block inserted at configurable positions. Both models share one backbone, so the
attention block is the only difference between them.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/BorisPetkovic70/cnn-self-attention-cifar10.git
cd cnn-self-attention-cifar10
pip install -r requirements.txt
```

## Project structure

```
cnn-self-attention-cifar10/
├── src/
│   ├── config.py            # ExperimentConfig: every setting of a run
│   ├── data.py              # CIFAR-10 loaders: 45k train / 5k val / 10k test
│   ├── utils.py             # seeding, device, checkpoints, parameter count
│   ├── trainer.py           # Trainer: optimizer, scheduler, AMP, epoch loops, history
│   ├── runner.py            # run_experiment(cfg): train, test once, write the result files
│   ├── metrics.py           # predictions, accuracy, confusion matrix, per-class accuracy
│   ├── viz.py               # training curves, confusion heatmap, attention maps, comparison bars
│   └── models/
│       ├── blocks.py        # shared VGG backbone (stem, stage1..stage4) and head
│       ├── baseline.py      # BaselineVGG
│       ├── attention.py     # SpatialSelfAttention (SAGAN-style, learnable gamma)
│       ├── hybrid.py        # AttentionVGG: backbone + attention after the stages in attn_pos
│       └── factory.py       # build_model(cfg): "baseline" | "hybrid"
├── scripts/
│   └── run_experiment.py    # command line: every ExperimentConfig field is a --flag
├── notebooks/
│   └── experiments.ipynb    # Colab driver for all experiment runs
├── tests/                   # shape, gradient, runner, metrics and plot tests (CPU, seconds)
├── docs/
│   ├── experiment_log.md    # rules, all runs, the chosen position and the conclusion
│   └── analysis.md          # per-class accuracy, cat/dog errors, gamma, attention maps
└── results/
    ├── results.csv          # one row per run: config and final metrics
    ├── logs/                # <run_name>.json: config, history, gamma, confusion matrix
    ├── figures/             # all plots
    └── checkpoints/         # best-validation weights (not committed)
```

The baseline and the hybrid model are built from the same `build_backbone()`, so the attention
blocks are the only difference between them. `attn_pos` places them, e.g. `"after_stage1"` or
`"after_stage1,after_stage3"`.

## Reproduction

**1. Check the setup (CPU, about a minute).** The tests and a smoke run of 5 batches check the
whole pipeline. CIFAR-10 is downloaded to `data/` on the first run. Smoke runs
(`--fast_dev_run > 0`) write no log and no `results.csv` row.

```bash
python -m pytest tests -q
python scripts/run_experiment.py --model hybrid --attn_pos after_stage1 --epochs 1 --batch_size 32 --fast_dev_run 5 --amp false
```

**2. Run one experiment (GPU).** Every `ExperimentConfig` field is a command-line flag; settings
left out keep their defaults (30 epochs, SGD, lr 0.05, cosine schedule, batch 128, seed 42).

```bash
python scripts/run_experiment.py --model baseline
python scripts/run_experiment.py --model hybrid --attn_pos after_stage1 --seed 2
```

The run name is built from the settings that differ from the defaults, e.g. `hybrid_stage1_s2`
or `baseline_lr-0.1_s42`. Each run writes `results/logs/<run_name>.json`, appends one row to
`results/results.csv` and saves the best-validation weights to
`results/checkpoints/<run_name>.pth`. The test set is evaluated once, on those weights.

**3. Run all experiments (Colab).** `notebooks/experiments.ipynb` runs the full plan from
`docs/experiment_log.md` (34 runs on a T4 GPU, about 6 hours). Set `BRANCH = "main"` in the
first cell, select a T4 GPU runtime and run the cells in order. Results go to Google Drive
(`cnn_results/`), so a disconnect loses at most the current run; finished runs are skipped.

**4. Recreate the figures from the saved results (CPU, no training).**

```python
import json
from src import viz

csv = "results/results.csv"
viz.plot_comparison_bars(csv, "results/figures/comparison_positions.png",
                         ["baseline", "hybrid_stem", "hybrid_stage1", "hybrid_stage2",
                          "hybrid_stage3", "hybrid_stage4"], seeds=(42, 0, 1))
viz.plot_comparison_bars(csv, "results/figures/comparison_confirm.png",
                         ["baseline", "hybrid_stage1"], seeds=(2, 3, 4))

history = json.load(open("results/logs/hybrid_stage1_s2.json"))["history"]
viz.plot_history({"hybrid_stage1_s2": history}, "acc")
```

Seeds 42, 0, 1 chose the attention position and seeds 2, 3, 4 confirmed it, so the two sets are
never plotted together. The numbers in `docs/analysis.md` come from the logs, and the file
shows the code. The attention maps need the checkpoint `hybrid_stage1_s42.pth` from the
training run, since checkpoints are not committed.

## Results

_To be added._

## Analysis

_To be added._

## Conclusions

_To be added._
