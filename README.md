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

_To be added._

## Results

_To be added._

## Analysis

_To be added._

## Conclusions

_To be added._
