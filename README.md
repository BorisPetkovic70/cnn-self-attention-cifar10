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
│   ├── experiments.ipynb    # Colab driver for all experiment runs
│   └── final_report.ipynb   # every result table and figure, built from the saved results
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

All 34 runs trained for 30 epochs on a T4 GPU with the same data, code and settings. Only the
setting being tested changed. Every table and figure below is rebuilt from the saved results in
`notebooks/final_report.ipynb`, and `docs/experiment_log.md` has the full log.

**How to read the numbers.** *Accuracy* is the share of test images classified correctly. One
point is 1 % = 100 of the 10,000 test images. A *seed* fixes all randomness of a run (starting
weights, image order, random crops), so the same model trained with two seeds scores slightly
differently. A real effect must be larger than this seed noise.

**How we decided.** We fixed the rules before the first run, so the results could not steer the
choices:

1. Pick the attention position by **validation** accuracy (5,000 images held out from training),
   averaged over seeds 42, 0 and 1.
2. Confirm it on **three new seeds (2, 3, 4)**. The best of six models is partly lucky, so its
   score on the seeds that chose it is too high. Only the new seeds count for the main result.
3. Compare each attention run with a baseline run **on the same seed**, and look at the difference.

### 1. Where to put the attention block (seeds 42, 0, 1)

| Model | Validation % | Gain | Test % | Extra parameters | Seconds / epoch |
| :--- | ---: | ---: | ---: | ---: | ---: |
| baseline | 92.64 | — | 91.78 | 0 (of 4.69 M) | 18.9 |
| after stem (32×32) | 92.85 | +0.21 | 91.84 | +5,201 | 35.5 |
| **after stage1 (16×16)** | **92.97** | **+0.33** | 91.90 | +5,201 | 19.3 |
| after stage2 (8×8) | 92.81 | +0.17 | 91.94 | +20,641 | 19.1 |
| after stage3 (4×4) | 92.65 | +0.01 | 91.95 | +82,241 | 19.3 |
| after stage4 (4×4) | 92.45 | −0.19 | 91.69 | +328,321 | 19.6 |

![Positions](results/figures/comparison_positions.png)

Attention after `stage1` had the best validation score, so it became **BEST**. All six models
lie within about 0.5 points, and the test order differs from the validation order. Both are
signs that the differences are mostly noise.

### 2. Main result: BEST against the baseline on new seeds (2, 3, 4)

| Seed | Baseline test % | BEST test % | Difference |
| :--- | ---: | ---: | ---: |
| 2 | 91.93 | 92.53 | +0.60 |
| 3 | 91.98 | 91.62 | −0.36 |
| 4 | 91.67 | 91.93 | +0.26 |
| **Mean** | | | **+0.17** |

**How sure can we be?** A 95 % confidence interval gives the range where the true average
difference (over endless seeds) most likely lies:

* the mean difference: d̄ = (0.60 − 0.36 + 0.26) / 3 = **+0.17**
* the standard deviation, which measures how much the three differences disagree: **s = 0.49**
* the standard error, which measures how much an *average of three* would move with new seeds:
  SE = s / √3 = **0.28**
* the interval: d̄ ± t · SE = 0.17 ± 4.303 × 0.28 = **0.17 ± 1.21 → [−1.04, +1.38]**

With many runs, t would be about 2. With only three values the spread itself is a rough guess, so
the Student's t table asks for a wider margin (t = 4.303). The interval **contains 0**. A true
effect of zero fits the data, and so does a small gain or a small loss.

![Confirmation](results/figures/comparison_confirm.png)

### 3. Training settings (seed 42, one run each)

| Setting | Baseline test % | BEST test % | Difference |
| :--- | ---: | ---: | ---: |
| Default | 91.71 | 91.85 | +0.14 |
| Learning rate 0.01 | 91.00 | 90.59 | −0.41 |
| Learning rate 0.1 | 92.36 | 92.34 | −0.02 |
| Weight decay 0 | 90.92 | 91.10 | +0.18 |
| Dropout 0 | 91.97 | 91.75 | −0.22 |
| No augmentation | 88.19 | 88.29 | +0.10 |

With a single run, only differences of about 1 point or more mean something. None comes close.

## Analysis

**The early lead was mostly luck.** BEST led by +0.33 on validation over the seeds that chose it.
On the new seeds its validation lead was −0.05, and its test gain of +0.17 is far inside the noise.
This is why the choice and the final measurement use different seeds.

**The position changes the cost more than the accuracy.** Attention compares every position with
every other one, so its cost grows with the square of the number of positions. At `stem` that is
1,024 × 1,024 comparisons per image, and an epoch takes almost twice as long. Deeper stages have
few positions but many channels, so the block there adds parameters instead: +7 % at `stage4`,
which also gave a slightly higher test loss on all three seeds.

**Settings matter more than attention.** Both models rose and fell together with every setting.
Without augmentation (random shifts and flips of the training images) both lost about 3.5 points.
A learning rate of 0.1 gave both about +0.6. No setting made attention useful.

**The network did use the block.** `gamma`, the weight of the attention output, starts at 0, so
the hybrid begins as the baseline. In all 23 attention runs its size ended between 0.36 and 1.98, far from 0, so
training chose to use attention, but this did not raise accuracy.

**The block mostly adds a global summary.** In the attention maps, a position on the object and one
on the background look at the same few strong edges
(`results/figures/attention_stage1_s42_*.png`). Every position gets roughly the same summary of
the image. A CNN that already sees almost the whole 32×32 image by its last stage gains little from
that. This is a plausible explanation, seen on four images, not a measured result.

**Per class, the changes cancel out.** Bird (+1.4) and dog (+1.2) improve, while cat (−1.5) is
the only class worse on all three seeds. With ten classes, one such class is expected by chance.
Cat ↔ dog stays the most common mistake for both models (`docs/analysis.md`).

## Conclusions

* **One self-attention block did not measurably improve a VGG-style CNN on CIFAR-10.** The
  confirmed gain is +0.17 points, with a 95 % interval of −1.04 to +1.38.
* **Where the block sits changes its cost, not its accuracy.** All positions were within about
  0.5 points. `stem` doubled the training time, and `stage4` added 7 % more parameters.
* **Training choices matter far more.** Data augmentation alone was worth about 3.5 points.
* **Because there was no gain, the planned control model (attention without the comparison
  between positions) was not run.** We had decided beforehand to run it only for a gain of at
  least +0.3.

**Limitations.** Three confirmation seeds can only detect gains larger than about 1 point. The
setting experiments used one seed each. We tested one network, one kind of attention (a single
head), 32×32 images and 30 epochs. Attention is known to help more on larger images, where an
ordinary CNN cannot see the whole image at once.
