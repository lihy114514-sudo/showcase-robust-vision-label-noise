from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
RANDOM_SEED = 42


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    channels: int
    classes: int


DATASETS = {
    "fashion_mnist": DatasetSpec("fashion_mnist", "Fashion-MNIST", 1, 10),
    "cifar10": DatasetSpec("cifar10", "CIFAR-10", 3, 10),
}
