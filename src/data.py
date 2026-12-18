from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from src.config import DATASETS, RAW_DATA_DIR, DatasetSpec


def get_dataset_spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {name}. Choose one of {sorted(DATASETS)}") from exc


def load_dataset(name: str, train: bool, download: bool = True) -> Dataset:
    """Load an official torchvision dataset into an ignored local data directory."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    transform = transforms.ToTensor()
    if name == "fashion_mnist":
        return datasets.FashionMNIST(root=RAW_DATA_DIR, train=train, download=download, transform=transform)
    if name == "cifar10":
        return datasets.CIFAR10(root=RAW_DATA_DIR, train=train, download=download, transform=transform)
    get_dataset_spec(name)
    raise AssertionError("Unreachable")


def clean_targets(dataset: Dataset) -> torch.Tensor:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise TypeError("Dataset does not expose targets needed for reproducible noise injection.")
    return torch.as_tensor(targets, dtype=torch.long)


def deterministic_subset(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    if limit <= 0:
        raise ValueError("limit must be positive when provided")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


class LabelOverrideDataset(Dataset):
    """Wrap a torchvision dataset while retaining clean labels separately from noisy labels."""

    def __init__(self, dataset: Dataset, labels: Sequence[int] | torch.Tensor) -> None:
        if len(dataset) != len(labels):
            raise ValueError("Dataset and label sequence lengths must match")
        self.dataset = dataset
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, _ = self.dataset[index]
        return image, self.labels[index]
