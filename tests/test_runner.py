"""Run naming, config checks and result files, on a tiny fake dataset."""

import csv
import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import runner
from src.config import ExperimentConfig
from src.trainer import build_scheduler


@pytest.mark.parametrize("settings, name", [
    ({}, "baseline_s42"),
    ({"lr": 0.1}, "baseline_lr-0.1_s42"),
    ({"weight_decay": 0}, "baseline_weight_decay-0_s42"),
    ({"augment": False, "seed": 1}, "baseline_augment-0_s1"),
    ({"optimizer": "adamw", "lr": 1e-3}, "baseline_optimizer-adamw_lr-0.001_s42"),
    ({"model": "hybrid", "attn_pos": "after_stage1,after_stage2"}, "hybrid_stage1-stage2_s42"),
    ({"model": "hybrid", "attn_pos": "after_stage1, after_stage2"}, "hybrid_stage1-stage2_s42"),
    ({"out_dir": "/tmp/x", "fast_dev_run": 2}, "baseline_s42"),
])
def test_auto_run_name(settings: dict, name: str) -> None:
    assert ExperimentConfig(**settings).run_name == name


@pytest.mark.parametrize("model, attn_pos", [("hybrid", "none"), ("baseline", "after_stage1")])
def test_config_rejects_mismatched_attention(model: str, attn_pos: str) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(model=model, attn_pos=attn_pos)


def test_step_scheduler_drops_lr_twice() -> None:
    cfg = ExperimentConfig(epochs=4, scheduler="step", lr=1.0)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=cfg.lr)
    scheduler = build_scheduler(optimizer, cfg)
    lrs = []
    for _ in range(cfg.epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs == pytest.approx([1.0, 1.0, 0.1, 0.01])


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run an experiment for one epoch on 8 random images, writing to ``tmp_path``."""
    loader = DataLoader(TensorDataset(torch.randn(8, 3, 32, 32), torch.arange(8)), batch_size=4)
    monkeypatch.setattr(runner, "get_dataloaders", lambda cfg: (loader, loader, loader))
    return lambda **settings: runner.run_experiment(
        ExperimentConfig(epochs=1, out_dir=str(tmp_path), **settings)
    )


def test_run_writes_log_and_row(run, tmp_path) -> None:
    result = run(model="hybrid", attn_pos="after_stage1")
    name = result.config.run_name
    log = json.loads((tmp_path / "logs" / f"{name}.json").read_text())
    assert log["best_epoch"] == 1
    assert list(log["gamma"]) == ["stage1"]
    assert sum(map(sum, log["confusion_matrix"])) == 8
    with (tmp_path / "results.csv").open(newline="") as f:
        assert [row["run_name"] for row in csv.DictReader(f)] == [name]


@pytest.mark.parametrize("kept", ["log", "checkpoint", "row"])
def test_any_leftover_blocks_the_same_name(run, tmp_path, kept: str) -> None:
    name = run().config.run_name
    files = {
        "log": tmp_path / "logs" / f"{name}.json",
        "checkpoint": tmp_path / "checkpoints" / f"{name}.pth",
        "row": tmp_path / "results.csv",
    }
    for key, path in files.items():
        if key != kept:
            path.unlink()
    with pytest.raises(FileExistsError):
        run()


def test_changed_csv_columns_are_rejected(run, tmp_path) -> None:
    (tmp_path / "results.csv").write_text("run_name,other\n")
    with pytest.raises(ValueError):
        run()


def test_smoke_run_leaves_real_results_untouched(run, tmp_path) -> None:
    name = run().config.run_name
    files = [tmp_path / "logs" / f"{name}.json", tmp_path / "checkpoints" / f"{name}.pth",
             tmp_path / "results.csv"]
    before = [path.read_bytes() for path in files]
    run(fast_dev_run=1)
    run(fast_dev_run=1)
    assert [path.read_bytes() for path in files] == before
