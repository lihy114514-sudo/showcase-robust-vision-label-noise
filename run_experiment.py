from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import torch
from torch.utils.data import DataLoader

from src.config import RANDOM_SEED, RESULTS_DIR
from src.data import LabelOverrideDataset, clean_targets, deterministic_subset, get_dataset_spec, load_dataset
from src.models import SmallCNN
from src.noise import empirical_transition_matrix, inject_symmetric_noise
from src.training import accuracy, set_seed, train_coteaching_epoch, train_standard_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a clean-room label-noise robustness experiment.")
    parser.add_argument("--dataset", choices=["fashion_mnist", "cifar10"], default="fashion_mnist")
    parser.add_argument("--method", choices=["baseline", "forward", "coteaching"], default="forward")
    parser.add_argument("--noise-rate", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=None, help="Optional deterministic subset for a quick smoke run.")
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    set_seed(args.seed)
    spec = get_dataset_spec(args.dataset)
    train_clean = load_dataset(args.dataset, train=True)
    test_clean = load_dataset(args.dataset, train=False)
    train_clean = deterministic_subset(train_clean, args.max_train, args.seed)
    test_clean = deterministic_subset(test_clean, args.max_test, args.seed + 1)
    clean = clean_targets(train_clean.dataset if hasattr(train_clean, "dataset") else train_clean)
    if hasattr(train_clean, "indices"):
        clean = clean[torch.as_tensor(train_clean.indices)]
    noisy, transition = inject_symmetric_noise(clean, spec.classes, args.noise_rate, args.seed)
    train_noisy = LabelOverrideDataset(train_clean, noisy)
    train_loader = DataLoader(train_noisy, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_clean, batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(spec.channels, spec.classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history: list[dict[str, float | int]] = []
    if args.method == "coteaching":
        # Construct a second model after the first so it has an independent initialisation.
        model_b = SmallCNN(spec.channels, spec.classes).to(device)
        optimizer_b = torch.optim.Adam(model_b.parameters(), lr=args.learning_rate)
    for epoch in range(1, args.epochs + 1):
        if args.method == "baseline":
            loss = train_standard_epoch(model, train_loader, optimizer, device)
            score = accuracy(model, test_loader, device)
        elif args.method == "forward":
            loss = train_standard_epoch(model, train_loader, optimizer, device, transition)
            score = accuracy(model, test_loader, device)
        else:
            loss = train_coteaching_epoch(model, model_b, train_loader, optimizer, optimizer_b, device, args.noise_rate)
            score = max(accuracy(model, test_loader, device), accuracy(model_b, test_loader, device))
        history.append({"epoch": epoch, "train_loss": loss, "test_accuracy": score})
        print(f"epoch={epoch} loss={loss:.4f} test_accuracy={score:.4f}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "project": "robust-vision-label-noise",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": spec.display_name,
        "method": args.method,
        "noise_type": "symmetric",
        "noise_rate": args.noise_rate,
        "seed": args.seed,
        "train_examples": len(train_noisy),
        "test_examples": len(test_clean),
        "device": str(device),
        "theoretical_transition_matrix": transition.tolist(),
        "empirical_transition_matrix": empirical_transition_matrix(clean, noisy, spec.classes).tolist(),
        "history": history,
    }
    target = RESULTS_DIR / f"{args.dataset}_{args.method}_noise_{args.noise_rate:.2f}.json"
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved ignored local result: {target}")


if __name__ == "__main__":
    main()
