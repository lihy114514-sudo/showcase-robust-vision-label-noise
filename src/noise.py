from __future__ import annotations

import torch


def symmetric_transition_matrix(classes: int, noise_rate: float) -> torch.Tensor:
    """Return T where T[i, j] = P(observed=j | clean=i)."""
    if classes < 2:
        raise ValueError("classes must be at least 2")
    if not 0.0 <= noise_rate < 1.0:
        raise ValueError("noise_rate must be in [0, 1)")
    off_diagonal = noise_rate / (classes - 1)
    matrix = torch.full((classes, classes), off_diagonal, dtype=torch.float32)
    matrix.fill_diagonal_(1.0 - noise_rate)
    return matrix


def inject_symmetric_noise(labels: torch.Tensor, classes: int, noise_rate: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independently flip a controlled share of labels, never to their original class."""
    clean = torch.as_tensor(labels, dtype=torch.long).clone()
    if clean.numel() == 0:
        raise ValueError("labels cannot be empty")
    if clean.min().item() < 0 or clean.max().item() >= classes:
        raise ValueError("labels must be in [0, classes)")
    generator = torch.Generator().manual_seed(seed)
    flip_mask = torch.rand(clean.shape, generator=generator) < noise_rate
    alternatives = torch.randint(0, classes - 1, clean.shape, generator=generator)
    alternatives = alternatives + (alternatives >= clean).long()
    noisy = torch.where(flip_mask, alternatives, clean)
    return noisy, symmetric_transition_matrix(classes, noise_rate)


def empirical_transition_matrix(clean: torch.Tensor, noisy: torch.Tensor, classes: int) -> torch.Tensor:
    matrix = torch.zeros((classes, classes), dtype=torch.float32)
    for source in range(classes):
        mask = clean == source
        if mask.any():
            matrix[source] = torch.bincount(noisy[mask], minlength=classes).float() / mask.sum()
    return matrix
