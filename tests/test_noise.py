import torch

from src.noise import empirical_transition_matrix, inject_symmetric_noise, symmetric_transition_matrix
from src.training import forward_corrected_loss


def test_transition_matrix_is_row_stochastic() -> None:
    matrix = symmetric_transition_matrix(classes=4, noise_rate=0.3)
    assert torch.allclose(matrix.sum(dim=1), torch.ones(4))
    assert torch.allclose(torch.diag(matrix), torch.full((4,), 0.7))


def test_noise_injection_is_reproducible_and_never_creates_invalid_labels() -> None:
    labels = torch.arange(100).remainder(5)
    noisy_a, _ = inject_symmetric_noise(labels, classes=5, noise_rate=0.4, seed=7)
    noisy_b, _ = inject_symmetric_noise(labels, classes=5, noise_rate=0.4, seed=7)
    assert torch.equal(noisy_a, noisy_b)
    assert noisy_a.min().item() >= 0
    assert noisy_a.max().item() < 5
    empirical = empirical_transition_matrix(labels, noisy_a, classes=5)
    assert torch.allclose(empirical.sum(dim=1), torch.ones(5))


def test_forward_corrected_loss_is_finite() -> None:
    logits = torch.randn(6, 3, requires_grad=True)
    observed = torch.tensor([0, 1, 2, 0, 1, 2])
    loss = forward_corrected_loss(logits, observed, symmetric_transition_matrix(3, 0.2))
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
