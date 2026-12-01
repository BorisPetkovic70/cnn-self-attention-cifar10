"""Experiment configuration: the single source of truth for every run setting."""

from dataclasses import asdict, dataclass, fields

# Fields left out of the automatic name: already in it, or without effect on the trained model
UNNAMED_FIELDS = {"run_name", "model", "attn_pos", "seed", "num_workers", "fast_dev_run",
                  "data_dir", "out_dir"}


@dataclass
class ExperimentConfig:
    """All settings for one training run.

    An empty ``run_name`` is filled in from the model, attention position, every non-default
    training setting and the seed, e.g. ``hybrid_stage1-stage2_lr-0.1_s42``.

    Raises:
        ValueError: If a hybrid has no ``attn_pos``, or a baseline has one.
    """

    run_name: str = ""
    # --- structure ---
    model: str = "baseline"          # "baseline" | "hybrid"
    attn_pos: str = "none"           # "none" | "after_stage1" | "after_stage1,after_stage2" | ...
    attn_reduction: int = 8          # Q/K bottleneck C//reduction
    dropout: float = 0.3
    # --- optimization ---
    epochs: int = 30
    batch_size: int = 128
    optimizer: str = "sgd"           # "sgd" | "adam" | "adamw"
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4       # L2 regularization
    scheduler: str = "cosine"        # "none" | "cosine" | "step"
    label_smoothing: float = 0.0
    # --- data ---
    augment: bool = True
    val_split: float = 0.1
    # --- infra ---
    seed: int = 42
    num_workers: int = 2
    # Automatic mixed precision (CUDA only): PyTorch picks the float type by operation, not by value.
    # Heavy ones (convolution, matmul) run in float16, which is faster but overflows above 65504;
    # sensitive ones (softmax, loss) run in float32. The attention scores are a matmul that could
    # overflow, so attention.py turns autocast off for them and computes them in float32.
    amp: bool = True
    fast_dev_run: int = 0            # >0 → use only N batches per epoch
    data_dir: str = "./data"
    out_dir: str = "./results"

    def __post_init__(self) -> None:
        if self.model == "hybrid" and self.attn_pos == "none":
            raise ValueError("model 'hybrid' needs an attn_pos, e.g. 'after_stage1'")
        if self.model == "baseline" and self.attn_pos != "none":
            raise ValueError(f"model 'baseline' has no attention, got attn_pos {self.attn_pos!r}")
        self.attn_pos = self.attn_pos.replace(" ", "")  # spaces would end up in the run name
        if not self.run_name:
            parts = [self.model]
            if self.attn_pos != "none":
                parts.append(self.attn_pos.replace("after_", "").replace(",", "-"))
            for f in fields(self):
                value = getattr(self, f.name)
                if f.name not in UNNAMED_FIELDS and value != f.default:
                    text = value if isinstance(value, str) else f"{value:g}"  # 0 and 0.0 -> "0"
                    parts.append(f"{f.name}-{text}")
            parts.append(f"s{self.seed}")
            self.run_name = "_".join(parts)

    def to_dict(self) -> dict:
        """Return the config as a plain dict for JSON logs and CSV rows."""
        return asdict(self)
