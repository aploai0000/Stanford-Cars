import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import torch


ALLOWED_STRATEGIES = frozenset({
    "full fine tuning",
    "partial fine tuning",
    "feature extraction",
    "baseline",
})
ALLOWED_OPTIMIZERS = frozenset({
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
})
ALLOWED_LOSS_FUNCTIONS = frozenset({
    "CrossEntropyLoss",
    "NLLLoss",
    "BCEWithLogitsLoss",
    "MSELoss",
})
ALLOWED_SCHEDULERS = frozenset({
    "plateau",
    "StepLR",
    "CosineAnnealingLR",
    "ExponentialLR",
    "OneCycleLR",
})

NUM_CLASSES = 196


@dataclass(frozen=True)
class Configs:
    epochs: int = 50
    batch_size: int = 128
    seed: int = 42
    strategy: str = "full fine tuning"
    optimizer: str = "Adam"
    loss_fn: str = "CrossEntropyLoss"
    min_delta: float = 1e-4
    scheduler: str = "plateau"
    alpha: int = 0.2
    train_suffel: bool = True
    val_suffel: bool = False
    test_shuffel: bool = False
    patience: int = 10
    mode: str = "min"
    factor: int = 0.5
    pin: int = 2
    num_classes: int = field(default=NUM_CLASSES, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

        if not isinstance(self.min_delta, (int, float)) or isinstance(self.min_delta, bool) or self.min_delta < 0:
            raise ValueError("min_delta must be a non-negative number")

        for field_name in ("strategy", "optimizer", "loss_fn", "scheduler"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        allowed_by_field = {
            "strategy": ALLOWED_STRATEGIES,
            "optimizer": ALLOWED_OPTIMIZERS,
            "loss_fn": ALLOWED_LOSS_FUNCTIONS,
            "scheduler": ALLOWED_SCHEDULERS,
        }

        for field_name, allowed_values in allowed_by_field.items():
            value = getattr(self, field_name)
            if value not in allowed_values:
                allowed_names = ", ".join(sorted(allowed_values))
                raise ValueError(
                    f"invalid {field_name} {value!r}; allowed values: {allowed_names}"
                )


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def save_config(config: Configs, path: str | os.PathLike[str]) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        raise ValueError("only JSON config files are supported")
    _atomic_write_json(destination, asdict(config))
    return destination


def load_config(path: str | os.PathLike[str]) -> Configs:
    source = Path(path)
    if source.suffix.lower() != ".json":
        raise ValueError("only JSON config files are supported")
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("config JSON root must be an object")
    if "num_classes" in data:
        if data["num_classes"] != NUM_CLASSES:
            raise ValueError(f"num_classes is fixed at {NUM_CLASSES}")
        del data["num_classes"]
    return Configs(**data)
