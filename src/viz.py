"""Plots for training curves, confusion matrices, attention maps and run comparisons.

Each function draws one matplotlib figure and saves it to ``save_path`` when given.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import torch
from torch import Tensor, nn

from src.data import CIFAR10_MEAN, CIFAR10_STD

# Fixed categorical order: run i always gets color i, so a run keeps its color across figures
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Sequential single-hue ramp (light = few, dark = many) for heatmaps
CM_CMAP = LinearSegmentedColormap.from_list(
    "blues", ["#f7fbff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def _finish(fig: Figure, save_path: str | None) -> None:
    """Tighten the layout and save the figure when ``save_path`` is given."""
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_history(
    histories: dict[str, dict], metric: str = "acc", save_path: str | None = None
) -> None:
    """Overlay train and val curves of several runs.

    Args:
        histories: Run label -> ``Trainer.fit()`` history.
        metric: ``"acc"`` or ``"loss"``.
        save_path: File to save the figure to.
    """
    if metric not in ("acc", "loss"):
        raise ValueError(f"metric must be 'acc' or 'loss', got {metric!r}")
    if len(histories) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} runs per plot, got {len(histories)}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for color, (label, history) in zip(SERIES_COLORS, histories.items()):
        epochs = range(1, len(history[f"val_{metric}"]) + 1)
        # Solid = validation, dashed = train, same color per run: the gap between them shows overfitting
        ax.plot(epochs, history[f"val_{metric}"], color=color, linewidth=2, label=f"{label} (val)")
        ax.plot(epochs, history[f"train_{metric}"], color=color, linewidth=1.5, linestyle="--",
                label=f"{label} (train)")

    name = "accuracy" if metric == "acc" else "loss"
    ax.set_xlabel("Epoch")
    ax.set_ylabel(name.capitalize())
    if metric == "acc":
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))  # history stores fractions in [0, 1]
    ax.set_title(f"Training curves: {name}")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    _finish(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    normalize: bool = True,
    save_path: str | None = None,
) -> None:
    """Draw an annotated confusion-matrix heatmap, rows normalized when ``normalize``."""
    n = len(class_names)
    if cm.shape != (n, n):
        raise ValueError(f"cm has shape {cm.shape}, expected ({n}, {n}) for {n} class names")

    if normalize:
        totals = cm.sum(axis=1, keepdims=True)
        # Row i = how images of true class i were predicted, as fractions summing to 1
        values = np.divide(cm, totals, out=np.zeros(cm.shape), where=totals > 0)
    else:
        values = cm

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(values, cmap=CM_CMAP, vmin=0, vmax=1 if normalize else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                 format=PercentFormatter(xmax=1.0) if normalize else None)

    threshold = values.max() / 2  # dark cells get white text, light cells dark text
    for i in range(n):
        for j in range(n):
            text = f"{values[i, j]:.0%}" if normalize else f"{values[i, j]:d}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if values[i, j] > threshold else "#1a1a19")

    ax.set_xticks(range(n), class_names, rotation=45, ha="right")
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    _finish(fig, save_path)


def plot_attention_map(
    model: nn.Module,
    image: Tensor,
    stage: str = "after_stage1",
    save_path: str | None = None,
) -> None:
    """Show where positions of a normalized image (3, 32, 32) attend at ``stage``.

    Four panels: the image with the two query positions marked, the attention of the center
    query (object), the attention of the corner query (background) and the attention each
    position receives on average over all queries.

    Raises:
        ValueError: If ``model`` has no attention block at ``stage``.
    """
    name = stage.removeprefix("after_")
    attn_blocks = getattr(model, "attn", {})
    if name not in attn_blocks:
        raise ValueError(f"No attention block at {stage!r}, model has {list(attn_blocks)}")
    block = attn_blocks[name]

    was_training, was_storing = model.training, block.store_attn
    model.eval()
    block.store_attn = True
    try:
        with torch.no_grad():
            model(image.unsqueeze(0).to(next(model.parameters()).device))
        attn = block.last_attn[0].cpu().numpy()  # (N, N), row i = where query i attends
    finally:
        block.store_attn, block.last_attn = was_storing, None
        model.train(was_training)

    side = int(np.sqrt(attn.shape[0]))  # feature map is side x side, N = side**2
    queries = {"center": (side // 2, side // 2), "corner": (1, 1)}  # (row, col) on the feature map
    maps = {f"{label} query": attn[r * side + c].reshape(side, side) for label, (r, c) in queries.items()}
    maps["mean received"] = attn.mean(axis=0).reshape(side, side)  # column mean: attention each key gets

    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    picture = (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()  # (32, 32, 3)
    size = picture.shape[0]
    scale = size / side  # image pixels per feature-map cell
    extent = (-0.5, size - 0.5, size - 0.5, -0.5)  # stretch the map over the whole image

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].imshow(picture)
    axes[0].set_title("Image")
    for (label, (r, c)), color in zip(queries.items(), SERIES_COLORS):
        axes[0].scatter((c + 0.5) * scale - 0.5, (r + 0.5) * scale - 0.5, s=60, color=color,
                        edgecolors="white", linewidths=1.5, label=label)
    axes[0].legend(fontsize=8, loc="lower right", framealpha=0.85)  # white box: readable on any image
    for ax, (label, values) in zip(axes[1:], maps.items()):
        ax.imshow(picture)
        # nearest: one block per feature-map cell, the real resolution of the attention
        ax.imshow(values, cmap="inferno", alpha=0.6, extent=extent, interpolation="nearest")
        ax.set_title(label.capitalize())
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Attention {stage} ({side}×{side} positions, brighter = more attention)")
    _finish(fig, save_path)


def _run_group(run_name: str) -> str:
    """Strip the seed: ``"hybrid_stage1_s42"`` -> ``"hybrid_stage1"``."""
    return re.sub(r"_s\d+$", "", run_name)


def plot_comparison_bars(
    results_csv: str,
    save_path: str | None = None,
    runs: list[str] | None = None,
    seeds: tuple[int, ...] | None = None,
) -> None:
    """Bar chart of mean ± std validation and test accuracy per run group.

    A group is a run name without its seed, e.g. ``hybrid_stage1``. Keep the selection seeds
    (42, 0, 1) and the confirmation seeds (2, 3, 4) in separate calls: they are never pooled.

    Args:
        results_csv: Path to ``results.csv``.
        save_path: File to save the figure to.
        runs: Groups to show, in this order. ``None`` shows every group in file order.
        seeds: Seeds to include. ``None`` includes every seed.

    Raises:
        ValueError: If no group is selected or a group in ``runs`` has no run for ``seeds``.
    """
    with open(results_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if seeds is None or int(row["seed"]) in seeds:
            groups.setdefault(_run_group(row["run_name"]), []).append(row)

    names = list(groups) if runs is None else runs
    missing = [name for name in names if name not in groups]
    if not names or missing:
        raise ValueError(f"No runs for groups {missing or names} with seeds {seeds}")

    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6.0, 1.2 * len(names) + 2), 4.5))
    lows, highs = [], []
    for offset, column, label, color in (
        (-width / 2, "best_val_acc", "Validation", SERIES_COLORS[0]),
        (width / 2, "test_acc", "Test", SERIES_COLORS[1]),
    ):
        values = [np.array([float(row[column]) for row in groups[name]]) for name in names]
        means = np.array([v.mean() for v in values])
        # Sample std (ddof=1) over seeds; a single run has no spread, so it gets no error bar (NaN)
        stds = np.array([v.std(ddof=1) if len(v) > 1 else np.nan for v in values])
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, color=color, label=label)
        spread = np.nan_to_num(stds)
        lows.append((means - spread).min())
        highs.append((means + spread).max())

    # Differences are fractions of a point, so the axis is zoomed in and does not start at 0
    ax.set_ylim(min(lows) - 0.005, max(highs) + 0.005)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    if len(names) > 6:  # long label lists are rotated, so each label stays on one line
        ax.set_xticks(x, [f"{name} (n={len(groups[name])})" for name in names],
                      rotation=30, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(x, [f"{name}\nn={len(groups[name])}" for name in names])
    ax.set_ylabel("Accuracy (axis does not start at 0)")
    if seeds is None:
        seed_text = "all seeds"
    else:
        seed_text = ("seed " if len(seeds) == 1 else "seeds ") + ", ".join(map(str, seeds))
    ax.set_title(f"Mean ± std accuracy per run ({seed_text})")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    _finish(fig, save_path)
