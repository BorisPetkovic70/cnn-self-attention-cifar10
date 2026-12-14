# Analysis: Per-Class Accuracy, Cat/Dog Errors, `gamma` and Attention Maps

Supporting analysis for the experiment log (`docs/experiment_log.md`). Everything here is computed
from the saved run logs in `results/logs/` and the BEST checkpoint; no model was retrained.
Accuracies are in percent. "stage1" is the hybrid model with attention after `stage1` (BEST).

The main result is unchanged: on the confirmation seeds 2, 3, 4 stage1 gains +0.17 ± 1.21 test
points over the baseline, which is no measurable difference. The sections below look for effects
that the overall accuracy could hide.

## 1. Per-class test accuracy (confirmation seeds 2, 3, 4)

Mean over the three seeds. The difference is taken per seed (same seed for both models), then
averaged. Each class has 1,000 test images, so 1 point is 10 images.

| Class | Baseline | stage1 | stage1 − baseline | Per seed (2, 3, 4) |
| :--- | ---: | ---: | ---: | :--- |
| airplane | 93.80 | 93.37 | −0.43 | +0.4, +0.5, −2.2 |
| automobile | 96.20 | 96.30 | +0.10 | +0.4, −0.4, +0.3 |
| bird | 87.70 | 89.10 | +1.40 | +2.6, −0.5, +2.1 |
| cat | 84.40 | 82.90 | −1.50 | −0.9, −1.6, −2.0 |
| deer | 92.57 | 92.83 | +0.27 | +1.0, −0.6, +0.4 |
| dog | 86.57 | 87.73 | +1.17 | +1.3, 0.0, +2.2 |
| frog | 93.33 | 93.57 | +0.23 | +0.8, −1.1, +1.0 |
| horse | 94.13 | 94.37 | +0.23 | +0.3, +1.1, −0.7 |
| ship | 95.37 | 95.37 | 0.00 | 0.0, −0.2, +0.2 |
| truck | 94.53 | 94.73 | +0.20 | +0.1, −0.8, +1.3 |

* **Cat** is the only class that is worse on all three seeds (−1.50). This is weak evidence: if
  the true difference were zero, a class would be worse on all three seeds with probability 1/8,
  so about 1.25 of the 10 classes would show such a consistent drop by chance alone.
* **Bird** (+1.40) and **dog** (+1.17) gain the most, but each has one seed at or below zero.
* The per-class differences go in both directions and roughly cancel, which matches the
  near-zero overall difference.

Confusion matrices summed over seeds 2, 3, 4 (30,000 test predictions per model, rows normalized):
`results/figures/confusion_baseline_s2-4.png` and `results/figures/confusion_hybrid_stage1_s2-4.png`.

## 2. Cat/dog errors (confirmation seeds 2, 3, 4)

Cat ↔ dog is the largest confusion for both models: about 7 % of cats are predicted as dogs and
7 % of dogs as cats.

| Seed | Model | cat → dog | dog → cat | All errors |
| :--- | :--- | ---: | ---: | ---: |
| 2 | baseline | 76 | 73 | 807 |
| 2 | stage1 | 58 | 63 | 747 |
| 3 | baseline | 73 | 83 | 802 |
| 3 | stage1 | 86 | 82 | 838 |
| 4 | baseline | 58 | 88 | 833 |
| 4 | stage1 | 69 | 68 | 807 |

* Cat/dog swaps are 18.5 % of all baseline errors and 17.8 % of stage1 errors.
* stage1 has fewer cat/dog swaps on seeds 2 and 4 and more on seed 3. Attention does not
  consistently fix this confusion.
* The per-class shift in section 1 (cat down, dog up) means stage1 leans slightly more towards
  predicting "dog" for ambiguous images, rather than separating the two classes better.

## 3. Learned `gamma` per position (selection seeds 42, 0, 1)

`gamma` scales the attention branch: output = `x + gamma * attention(x)`. It starts at 0, so a
value far from 0 means the network learned to use the branch.

| Position | Mean \|gamma\| | Range of \|gamma\| |
| :--- | ---: | :--- |
| stem | 0.97 | 0.95 – 0.99 |
| stage1 | 0.71 | 0.69 – 0.74 |
| stage2 | 0.74 | 0.73 – 0.75 |
| stage3 | 0.39 | 0.36 – 0.42 |
| stage4 | 1.89 | 1.81 – 1.98 |

* **Only the size of `gamma` is meaningful, not its sign.** Flipping the sign of `gamma` and of
  the value convolution `V` gives the same function, so training lands on either sign at random
  (for example stage4: +1.89, −1.81, −1.98).
* Every position moved far from 0 on every seed: the network always used the attention branch,
  even though it brought no measurable accuracy gain.
* The size is consistent across seeds for each position, but it is not a direct measure of
  "how much attention matters": the output of `V` has a different scale at each position, and
  only the product `gamma * V(x)` reaches the next layer. Compare positions with care.
* stage1 on the confirmation seeds (2, 3, 4): \|gamma\| = 0.73, 0.71, 0.72, the same as on the
  selection seeds. In the parameter runs (seed 42) it stayed between 0.62 and 0.73, except with
  weight decay 0 (0.47). Weight decay acts on `gamma` and `V` directly, so the weight-decay-0
  value is not comparable with the others and is not interpreted.

## 4. Attention maps (BEST checkpoint, seed 42)

`results/figures/attention_stage1_s42_{cat,dog,ship,airplane}.png` show the first test image of
each of these four classes (not hand-picked). All four were classified correctly. Each figure shows
where a center query and a corner query attend, and the mean attention each position receives.

* **The center and the corner query attend to almost the same positions**, and both look like the
  mean. On these images the attention after stage1 is close to query-independent: every position
  gathers information from the same few salient spots (strong edges and contrasts, such as the
  nose of the airplane and the red hull of the ship), instead of each position looking at
  different, related parts of the object.
* Query-independent attention acts like a learned global summary added to every position. A
  CNN that already reaches a near-global receptive field by stage4 gets little new information
  from that, which is one plausible reason for the missing gain.
* This is an observation on four images, not a measured result.

## Reproducing the numbers

```python
import json
import numpy as np
from src.data import CIFAR10_CLASSES
from src.metrics import per_class_accuracy

def log(name: str) -> dict:
    return json.load(open(f"results/logs/{name}.json"))

cm = {m: [np.array(log(f"{m}_s{s}")["confusion_matrix"]) for s in (2, 3, 4)]
      for m in ("baseline", "hybrid_stage1")}
diff = np.mean([per_class_accuracy(h) - per_class_accuracy(b)
                for b, h in zip(cm["baseline"], cm["hybrid_stage1"])], axis=0)
cat, dog = CIFAR10_CLASSES.index("cat"), CIFAR10_CLASSES.index("dog")
swaps = {m: [(int(c[cat, dog]), int(c[dog, cat])) for c in cs] for m, cs in cm.items()}
gamma = {p: [log(f"hybrid_{p}_s{s}")["gamma"][p] for s in (42, 0, 1)]
         for p in ("stem", "stage1", "stage2", "stage3", "stage4")}
```
