# Experiment Log: Spatial Self-Attention in a VGG-Style CNN on CIFAR-10

The goal of this project is to test whether adding a single SAGAN-style spatial self-attention block improves a VGG-style CNN on CIFAR-10, and whether the position of that block inside the network matters.

All 34 runs were trained on Google Colab using a Tesla T4 GPU. Every run's configuration, training history, learned `gamma` value, confusion matrix, and code commit are saved in `results/logs/<run_name>.json`, and summarized in `results/results.csv`. All accuracies below are reported in percent.

## 1. Experimental Setup & Rules

Unless a run explicitly changes a hyperparameter, every model was trained with the exact same baseline setup:

* **Training:** 30 epochs, SGD (momentum `0.9`), initial learning rate `0.05` with cosine annealing, weight decay `5e-4`, dropout `0.3`, batch size `128`, AMP enabled.
* **Data:** CIFAR-10 split into 45k training / 5k validation images, with standard data augmentation (random crop and horizontal flip). Test accuracy is evaluated once using the checkpoint with the best validation accuracy.
* **Architecture:** The hybrid models insert one self-attention block using a residual connection, $x + \gamma \cdot \text{attention}(x)$, right after the chosen stage. Everything else is identical to the baseline VGG network.

To avoid cherry-picking results after seeing the numbers, we set four rules before running the experiments:

1. **Model selection on validation only:** Pick the best attention position using mean **validation** accuracy across seeds `42, 0, 1`. Do not look at test accuracy until all runs are finished.
2. **Fresh confirmation seeds:** Retrain the winning position and the baseline on **3 brand-new seeds** (`2, 3, 4`). Only these confirmation seeds count for the main result.
3. **Hyperparameter noise threshold:** Since the hyperparameter tests are single-seed runs (seed `42`), only treat differences of about `1.0` percentage point or more as meaningful.
4. **Control model rule:** Only run the control model ($x + \gamma \cdot V(x)$, without attention weights) if the confirmed mean test gain is at least `+0.3` points.

## 2. Testing Attention Positions (Seeds 42, 0, 1)

### Why test different stages?

Self-attention connects distant locations in a feature map, and what the network "sees" changes as data moves deeper:

* **Early stages (`stem`, `stage1`):** Large spatial grids ($32 \times 32$ or $16 \times 16$) with fewer channels. Features are simple (edges, colors, textures), but spatial locations are very precise.
* **Deeper stages (`stage3`, `stage4`):** Small spatial grids ($4 \times 4$) with many channels. Features are complex (object parts and shapes), while exact spatial location is much coarser.

Because of this trade-off, we tested placing the attention block at all 5 positions alongside the baseline, running 3 seeds for each.

### Validation Accuracy Results

| Seed | baseline | stage1 | stage2 | stage3 | stage4 | stem |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 92.40 | 92.90 | 92.80 | 92.58 | 92.52 | 92.76 |
| 0 | 92.62 | 92.84 | 92.70 | 92.64 | 92.54 | 93.04 |
| 1 | 92.90 | 93.18 | 92.94 | 92.72 | 92.28 | 92.74 |
| **Mean** | **92.64** | **92.97** | **92.81** | **92.65** | **92.45** | **92.85** |
| Std | 0.25 | 0.18 | 0.12 | 0.07 | 0.14 | 0.17 |
| **Gain vs. baseline** | — | **+0.33** | +0.17 | +0.01 | −0.19 | +0.21 |

**Selected model:** `after_stage1` achieved the highest mean validation accuracy (`+0.33` over baseline). `stem` and `stage2` were close behind (within `0.2` points).

### Computational Cost by Position

Because self-attention scales quadratically with the number of spatial positions ($O(N^2)$) while its $1 \times 1$ projection layers scale with channels ($O(C^2)$), early stages are slower to compute while deeper stages add more parameters:

| Position | Feature Map | Extra Parameters | Time / Epoch |
| :--- | :--- | :--- | :--- |
| baseline | — | 0 (4,692,426 total) | ~19.0 s |
| stem | 64 @ $32 \times 32$ | +5,201 | ~35.5 s |
| stage1 | 64 @ $16 \times 16$ | +5,201 | ~19.0 s |
| stage2 | 128 @ $8 \times 8$ | +20,641 | ~19.0 s |
| stage3 | 256 @ $4 \times 4$ | +82,241 | ~19.0 s |
| stage4 | 512 @ $4 \times 4$ | +328,321 | ~19.5 s |

### Validation vs. Test Ranking (Checked After All Runs)

After all experiments were done, we checked how these same checkpoints ranked on the test set (mean of seeds `42, 0, 1`):

| Rank | Validation (used to choose) | Test (reference only) |
| :--- | :--- | :--- |
| 1 | stage1 (92.97) | stage3 (91.95) |
| 2 | stem (92.85) | stage2 (91.94) |
| 3 | stage2 (92.81) | stage1 (91.90) |
| 4 | stage3 (92.65) | stem (91.84) |
| 5 | baseline (92.64) | baseline (91.78) |
| 6 | stage4 (92.45) | stage4 (91.69) |

Notice that the ranking flips on the test set (`stage1` drops to 3rd, `stage3` moves to 1st), and all positions sit within about `0.3` points of each other. If one position were genuinely much better, it would stay at the top on both sets. Only `stage4` stayed last on both.

## 3. Confirmation on Fresh Seeds (Seeds 2, 3, 4)

### Why re-test on new seeds?

When picking the best of 5 models on only 3 seeds, the winner is often partly lucky. To check whether `stage1`'s `+0.33` gain was real, we trained both `baseline` and `stage1` from scratch on 3 completely new seeds (`2, 3, 4`). Because both models share the same seed (same weight initialization and data order), we compared them directly per seed (a paired comparison).

| Seed | baseline (test) | stage1 (test) | Test Gain | Validation Gain |
| :--- | :--- | :--- | :--- | :--- |
| 2 | 91.93 | 92.53 | +0.60 | −0.24 |
| 3 | 91.98 | 91.62 | −0.36 | +0.12 |
| 4 | 91.67 | 91.93 | +0.26 | −0.04 |
| **Mean** | — | — | **+0.17 ± 1.21** | **−0.05** |

### How the Student's t Confidence Interval Works

With only 3 seeds, a mean gain of `+0.17` is not enough on its own—we need to know how much uncertainty is around that average. To estimate where the true average gain (over infinite seeds) lies, we calculated a **95% paired Student's t confidence interval**:

1. **Sample standard deviation ($s = 0.49$):** Measures how much the 3 individual seed gains (`+0.60`, `−0.36`, `+0.26`) spread out from each other.
2. **Standard error ($\text{SE} = \frac{s}{\sqrt{n}} = \frac{0.49}{\sqrt{3}} = 0.28$):** Estimates how much the *3-seed average itself* would bounce around if we repeated this 3-seed experiment with fresh seeds.
3. **Student's t-value ($t^* = 4.303$):** Because we only have $n = 3$ runs, we are estimating both the average and the spread from a tiny sample. The Student's t-distribution has wider tails than a standard Normal bell curve to account for that extra uncertainty. For 95% confidence (leaving 2.5% in each tail) and $df = n - 1 = 2$ degrees of freedom, the multiplier is $4.303$ (with a large sample, this would shrink down to about $1.96$).
4. **Final interval:**

$$0.17 \pm (4.303 \times 0.28) = 0.17 \pm 1.21 \implies [-1.04, +1.38]$$

### What this tells us

* **Inconclusive result:** The 95% confidence interval (`−1.04` to `+1.38`) easily contains `0`, and one of the three seeds was negative (`−0.36`). We cannot claim that attention improves accuracy.
* **Selection luck confirmed:** The `+0.33` validation advantage from the first 3 seeds completely disappeared on the new seeds (`−0.05`).
* **Control model skipped:** Because the confirmed mean test gain (`+0.17`) was below the pre-set `+0.3` threshold, the control model was not run (Rule 4).
* **Why we didn't switch to another stage:** Switching to `stage3` or `stage2` after seeing the test table would just repeat the same selection-by-luck problem and require another round of fresh seeds. Since every stage was within `~0.3` points of the baseline anyway, there was no real signal to chase.

## 4. Hyperparameter Sensitivity (Seed 42, Single Runs)

To check whether attention was simply being held back by the default training settings, we changed one hyperparameter at a time on seed `42` for both `baseline` and `stage1`:

| Setting Change | Baseline (val / test) | stage1 (val / test) | stage1 − baseline (test) |
| :--- | :--- | :--- | :--- |
| Default (none) | 92.40 / 91.71 | 92.90 / 91.85 | +0.14 |
| `lr = 0.01` | 91.66 / 91.00 | 91.84 / 90.59 | −0.41 |
| `lr = 0.1` | 93.48 / 92.36 | 93.14 / 92.34 | −0.02 |
| `weight_decay = 0` | 91.40 / 90.92 | 91.88 / 91.10 | +0.18 |
| `dropout = 0` | 92.76 / 91.97 | 92.66 / 91.75 | −0.22 |
| No augmentation | 88.44 / 88.19 | 88.82 / 88.29 | +0.10 |

* **Attention still makes no clear difference:** Every test difference between `stage1` and `baseline` stayed under `0.5` points (well below the `1.0`-point threshold for single-seed runs).
* **Training settings matter far more than attention:** Both models moved up and down together. Removing data augmentation caused both models to overfit (hitting 100% training accuracy, peaking early around epochs 19–20 instead of 27–30) and lose about `3.5` test points. Removing weight decay or lowering LR to `0.01` cost `0.7–1.0` points, while raising LR to `0.1` gained about `0.6` points for both models.
* **Why we didn't repeat this on other stages:** Single-seed runs can only reliably catch large differences ($\ge 1$ point). Since all stages were already within `~0.3` points of each other, running 40 more single-seed parameter tests on the other 4 stages would only measure random noise.

## 5. Observations

* **Higher test loss at `stage4`:** Across all 3 position seeds, `stage4` had a higher test loss (`0.33–0.34` vs. `0.27–0.28` baseline) at the same accuracy, suggesting slightly worse probability calibration.
* **Low seed 42 baseline:** The baseline scored unusually low on seed `42` (`92.40` val vs. `92.62–92.90` on other seeds), which made every attention position look artificially better on that single seed.
* **Validation vs. test sign flips:** On seeds `2` and `3`, `stage1` flipped between slightly better and slightly worse depending on whether we looked at validation or test—typical when true differences are near zero.
* **Training schedule:** Best checkpoints with augmentation always landed at epochs `26–30`, and `lr = 0.1` outperformed the default `0.05` for both models (`~+0.6` test). Longer training or a higher LR might lift both models slightly, while keeping the comparison fair.
* **Learned `gamma`:** `gamma` moved away from `0` in every run ($\vert\gamma\vert \approx 0.4\text{–}1.9$), meaning the network actively used the attention branch rather than turning it off.
* **Stem compute cost:** Attention after the `stem` ($32 \times 32$) took `~1.8x` longer per epoch (`~35.5 s` vs `~19 s`) for no measurable accuracy gain.

## 6. Conclusion

Adding a single SAGAN-style spatial self-attention block did not measurably improve this VGG-style CNN on CIFAR-10. Although `after_stage1` led on validation during selection (`+0.33` over 3 seeds), testing it on 3 fresh confirmation seeds gave `+0.17 ± 1.21` test points—an inconclusive result whose 95% confidence interval spans zero. Changing learning rate, weight decay, dropout, or data augmentation did not unlock any hidden benefit.

Overall, basic training choices—especially data augmentation (worth ~3.5 points)—mattered far more than adding self-attention. Any true accuracy effect from the attention block is too small to detect with 3 seeds, and the only consistent effect observed across all seeds was negative: placing attention at `stage4` increased test loss without improving accuracy.