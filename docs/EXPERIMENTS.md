# Experiment Log

Does a SAGAN-style spatial self-attention block improve the VGG baseline on CIFAR-10, and where?
All 34 runs below were trained on Colab with a Tesla T4. Every run's settings, history, `gamma`,
confusion matrix and code commit are in `results/logs/<run_name>.json`, and one row per run is in
`results/results.csv`. Accuracies are in percent.

## Setup

Fixed for every run unless the run name says otherwise: 30 epochs, SGD (momentum 0.9), lr 0.05,
cosine schedule, weight decay 5e-4, dropout 0.3, batch 128, augmentation (random crop and flip),
AMP, 45k/5k train/validation split, test evaluated once on the best-validation checkpoint.
The hybrid adds one attention block `x + gamma * attention(x)` after the named stage; everything
else is shared with the baseline.

Rules, decided before the runs:
1. Choose the position by mean **validation** accuracy over seeds 42, 0, 1. Test accuracy is not
   looked at until all runs are finished.
2. Confirm the chosen position against the baseline on **new** seeds 2, 3, 4. Only these seeds give
   the main result.
3. Parameter runs (one change each, seed 42, both models) are single runs: only differences of
   about 1 point or more are interpreted.
4. Run the control model (`x + gamma * V(x)`, no attention weights) only if the confirmed mean gain
   is at least +0.3 test points.



## Position (validation accuracy)

| Seed | baseline | stage1 | stage2 | stage3 | stage4 | stem |
|---|---|---|---|---|---|---|
| 42 | 92.40 | 92.90 | 92.80 | 92.58 | 92.52 | 92.76 |
| 0 | 92.62 | 92.84 | 92.70 | 92.64 | 92.54 | 93.04 |
| 1 | 92.90 | 93.18 | 92.94 | 92.72 | 92.28 | 92.74 |
| **Mean** | **92.64** | **92.97** | **92.81** | **92.65** | **92.45** | **92.85** |
| Std | 0.25 | 0.18 | 0.12 | 0.07 | 0.14 | 0.17 |
| Gain over baseline | | +0.33 | +0.17 | +0.01 | −0.19 | +0.21 |

**BEST = `after_stage1`**: the highest mean validation accuracy. Stem and stage2 are within
0.2 points, and the tie rule (first of stage1, stage2, stage3, stage4, stem) also gives stage1.

Cost of the block:

| Position | Feature map | Extra parameters | Time per epoch |
|---|---|---|---|
| baseline | | 0 (4,692,426) | ~19 s |
| stem | 64 @ 32×32 | +5,201 | ~35.5 s |
| stage1 | 64 @ 16×16 | +5,201 | ~19 s |
| stage2 | 128 @ 8×8 | +20,641 | ~19 s |
| stage3 | 256 @ 4×4 | +82,241 | ~19 s |
| stage4 | 512 @ 4×4 | +328,321 | ~19.5 s |

Every run also evaluated the test set once, on its best-validation checkpoint. These test results
were looked at only after confirmation and parameters run and were not used for any choice. Mean of seeds 42, 0, 1:

| Rank | Validation (used to choose) | Test (reference only) |
|---|---|---|
| 1 | stage1 92.97 | stage3 91.95 |
| 2 | stem 92.85 | stage2 91.94 |
| 3 | stage2 92.81 | stage1 91.90 |
| 4 | stage3 92.65 | stem 91.84 |
| 5 | baseline 92.64 | baseline 91.78 |
| 6 | stage4 92.45 | stage4 91.69 |

The positions rank differently on test (stage1 is third, stage3 first). A position that is really
better would rank high on both, so the differences between positions, all under 0.3 points, are
mostly noise. Only stage4 is last on both, and that difference is also small.

## Confirmation on new seeds (test accuracy)

| Seed | baseline | stage1 | Gain | Validation gain |
|---|---|---|---|---|
| 2 | 91.93 | 92.53 | +0.60 | −0.24 |
| 3 | 91.98 | 91.62 | −0.36 | +0.12 |
| 4 | 91.67 | 91.93 | +0.26 | −0.04 |
| **Mean** | | | **+0.17 ± 1.21** | −0.05 |

± is the 95% t-interval (2 degrees of freedom), so the gain lies between −1.04 and +1.38 points.

- The result is **inconclusive**: the interval contains 0, and one of three seeds is negative.
- The +0.33 validation gain from step 6 did not repeat on new seeds (−0.05). Choosing the best of
  five positions favours a position that was partly lucky.
- The mean gain is below +0.3, so **the control model was not run** (rule 4).

## Parameters (seed 42, single runs)

| Change | Baseline val / test | stage1 val / test | stage1 − baseline (test) |
|---|---|---|---|
| none (default) | 92.40 / 91.71 | 92.90 / 91.85 | +0.14 |
| lr 0.01 | 91.66 / 91.00 | 91.84 / 90.59 | −0.41 |
| lr 0.1 | 93.48 / 92.36 | 93.14 / 92.34 | −0.02 |
| weight decay 0 | 91.40 / 90.92 | 91.88 / 91.10 | +0.18 |
| dropout 0 | 92.76 / 91.97 | 92.66 / 91.75 | −0.22 |
| no augmentation | 88.44 / 88.19 | 88.82 / 88.29 | +0.10 |

- No change makes attention clearly better or worse: every difference is under 0.5 points.
- The settings move both models together. Removing augmentation costs about 3.5 points and
  attention does not make up for it. Weight decay 0 and lr 0.01 cost about 0.7–1 point, and lr 0.1
  gains about 0.6, each from a single run.
- Without augmentation the best epoch is 19–20 instead of 27–30: both models overfit.

## Other observations

- `gamma` moved away from 0 in every hybrid run (|gamma| ≈ 0.7 at stage1 and stage2, 0.4 at
  stage3, 1.9 at stage4, 1.0 at stem), so the network did not switch the block off. Its sign has no
  meaning, because V can flip sign with it, and its size alone does not show how much attention
  contributes, because V's scale is also learned.
- Attention after the stem costs about 1.8× the training time for no measurable gain.

## Conclusion

A single SAGAN-style attention block did not measurably improve this VGG network on CIFAR-10.
After stage1 was the best position on validation (+0.33 over 3 seeds), but on 3 new seeds the gain
was +0.17 ± 1.21 test points. None of the tested training settings changed this. Any real effect is
smaller than 3 seeds can detect.

## Data incident

`results.csv` on Drive was opened and saved in a spreadsheet program with a European number
format: its first 24 rows were changed (for example `0.924` became `9.239.999.651.908.870`), and
the missing line break joined two rows. The file was rebuilt from the 34 JSON logs with the same
writer as `runner.py`. The 10 rows written after the incident are identical to the rebuilt ones.
