"""Smoke tests: each plot runs on small fake inputs and writes its file."""

import matplotlib

matplotlib.use("Agg")  # no window; must run before pyplot is imported

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.viz import plot_comparison_bars, plot_confusion_matrix, plot_history


def _fake_history(n_epochs: int = 3) -> dict[str, list[float]]:
    return {
        "train_loss": [2.0, 1.5, 1.0][:n_epochs],
        "train_acc": [0.3, 0.5, 0.7][:n_epochs],
        "val_loss": [2.1, 1.7, 1.4][:n_epochs],
        "val_acc": [0.28, 0.45, 0.6][:n_epochs],
    }


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("metric", ["acc", "loss"])
def test_plot_history_saves_file(tmp_path, metric: str) -> None:
    path = tmp_path / "figures" / f"history_{metric}.png"  # parent folder does not exist yet
    plot_history({"baseline": _fake_history(), "hybrid": _fake_history()}, metric, str(path))
    assert path.stat().st_size > 0


def test_plot_history_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError):
        plot_history({"baseline": _fake_history()}, metric="f1")


@pytest.mark.parametrize("normalize", [True, False])
def test_plot_confusion_matrix_saves_file(tmp_path, normalize: bool) -> None:
    cm = np.array([[5, 1, 0], [0, 6, 0], [2, 0, 0]])  # last class never predicted correctly
    path = tmp_path / f"cm_{normalize}.png"
    plot_confusion_matrix(cm, ["cat", "dog", "frog"], normalize, str(path))
    assert path.stat().st_size > 0


def test_plot_confusion_matrix_rejects_wrong_class_count() -> None:
    with pytest.raises(ValueError):
        plot_confusion_matrix(np.zeros((3, 3), dtype=int), ["cat", "dog"])


def _fake_results_csv(path) -> str:
    # Only the columns plot_comparison_bars reads; hybrid_stage2 exists for seed 42 only
    path.write_text(
        "run_name,seed,best_val_acc,test_acc\n"
        "baseline_s42,42,0.924,0.917\n"
        "hybrid_stage1_s42,42,0.929,0.919\n"
        "hybrid_stage2_s42,42,0.928,0.920\n"
        "baseline_s2,2,0.928,0.919\n"
        "hybrid_stage1_s2,2,0.926,0.925\n"
        "baseline_s3,3,0.929,0.920\n"
        "hybrid_stage1_s3,3,0.930,0.916\n"
    )
    return str(path)


@pytest.mark.parametrize(
    "runs, seeds",
    [(None, None), (["baseline", "hybrid_stage1"], (2, 3)), (["hybrid_stage2"], (42,))],
)
def test_plot_comparison_bars_saves_file(tmp_path, runs, seeds) -> None:
    path = tmp_path / "figures" / "bars.png"
    plot_comparison_bars(_fake_results_csv(tmp_path / "results.csv"), str(path), runs, seeds)
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    "runs, seeds",
    [(["hybrid_stem"], None), (["hybrid_stage2"], (2, 3)), (None, (7,))],
)
def test_plot_comparison_bars_rejects_missing_runs(tmp_path, runs, seeds) -> None:
    with pytest.raises(ValueError):
        plot_comparison_bars(_fake_results_csv(tmp_path / "results.csv"), runs=runs, seeds=seeds)
