from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def forward_corrected_loss(logits: torch.Tensor, observed: torch.Tensor, transition: torch.Tensor) -> torch.Tensor:
    """Forward loss correction for a known clean-to-observed transition matrix."""
    clean_probabilities = torch.softmax(logits, dim=1)
    observed_probabilities = clean_probabilities @ transition.to(logits.device)
    return functional.nll_loss(torch.log(observed_probabilities.clamp_min(1e-8)), observed)


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu()
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    return correct / total if total else 0.0


def train_standard_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, transition: torch.Tensor | None = None) -> float:
    model.train()
    total_loss = total = 0.0
    for images, observed in loader:
        images, observed = images.to(device), observed.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = functional.cross_entropy(logits, observed) if transition is None else forward_corrected_loss(logits, observed, transition)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * observed.numel()
        total += observed.numel()
    return total_loss / total


def train_coteaching_epoch(model_a: nn.Module, model_b: nn.Module, loader: DataLoader, optimizer_a: torch.optim.Optimizer, optimizer_b: torch.optim.Optimizer, device: torch.device, forget_rate: float) -> float:
    """Two networks exchange their small-loss examples, following the Co-teaching idea."""
    model_a.train()
    model_b.train()
    total_loss = total = 0.0
    keep_fraction = max(0.05, 1.0 - forget_rate)
    for images, observed in loader:
        images, observed = images.to(device), observed.to(device)
        logits_a, logits_b = model_a(images), model_b(images)
        losses_a = functional.cross_entropy(logits_a, observed, reduction="none")
        losses_b = functional.cross_entropy(logits_b, observed, reduction="none")
        keep = max(1, int(keep_fraction * observed.numel()))
        selected_by_a = losses_a.argsort()[:keep]
        selected_by_b = losses_b.argsort()[:keep]
        loss_a = losses_a[selected_by_b].mean()
        loss_b = losses_b[selected_by_a].mean()
        optimizer_a.zero_grad()
        optimizer_b.zero_grad()
        (loss_a + loss_b).backward()
        optimizer_a.step()
        optimizer_b.step()
        total_loss += (loss_a.item() + loss_b.item()) * 0.5 * observed.numel()
        total += observed.numel()
    return total_loss / total
