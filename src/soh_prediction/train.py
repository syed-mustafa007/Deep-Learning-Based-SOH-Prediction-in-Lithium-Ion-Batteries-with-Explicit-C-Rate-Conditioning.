"""Train and evaluate the C-rate-aware SOH reference model."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import (
    SequenceDataset,
    generate_synthetic_dataset,
    groupwise_split,
    load_dataset,
)
from .metrics import regression_metrics
from .model import CRateAwareSOHNet, ModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_from_train(
    X_train: np.ndarray, X_other: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    scale = X_train.std(axis=(0, 2), keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return (
        (X_train - mean) / scale,
        (X_other - mean) / scale,
        (X_test - mean) / scale,
        mean.reshape(-1).astype(np.float32),
        scale.reshape(-1).astype(np.float32),
    )


def _predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start : start + batch_size]).to(device)
            predictions.append(model(batch).detach().cpu().numpy())
    return np.concatenate(predictions).astype(np.float32)


def _plot_history(history: list[dict[str, float]], out_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["train_loss"] for row in history], label="Train MSE")
    plt.plot(epochs, [row["validation_loss"] for row in history], label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error")
    plt.title("Training history")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_curve.png", dpi=150)
    plt.close()


def _plot_predictions(actual: np.ndarray, predicted: np.ndarray, out_dir: Path) -> None:
    plt.figure(figsize=(5, 5))
    plt.scatter(actual, predicted, alpha=0.75)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Actual SOH")
    plt.ylabel("Predicted SOH")
    plt.title("Test set: actual vs predicted SOH")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()


def _plot_error_by_rate(actual: np.ndarray, predicted: np.ndarray, rates: np.ndarray, out_dir: Path) -> None:
    unique_rates = np.unique(rates)
    labels, values = [], []
    for rate in unique_rates:
        mask = np.isclose(rates, rate)
        if mask.any():
            labels.append(f"{rate:g}C")
            values.append(float(np.mean(np.abs(actual[mask] - predicted[mask]))))
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values)
    plt.xlabel("C-rate")
    plt.ylabel("Mean absolute error")
    plt.title("Test MAE by C-rate")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "mae_by_c_rate.png", dpi=150)
    plt.close()


def train_model(
    dataset: SequenceDataset,
    output_dir: str | Path,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    patience: int = 15,
    seed: int = 42,
    device_name: str = "auto",
) -> dict:
    """Train, select on validation loss, evaluate once on the held-out test set."""
    dataset.validate(require_targets=True)
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or patience < 1:
        raise ValueError("epochs, batch_size, patience and learning_rate must be positive")
    set_seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_idx, val_idx, test_idx = groupwise_split(dataset.groups, seed=seed)
    X_train, X_val, X_test, scaler_mean, scaler_scale = _normalize_from_train(
        dataset.X[train_idx], dataset.X[val_idx], dataset.X[test_idx]
    )
    y_train = dataset.y[train_idx]
    y_val = dataset.y[val_idx]
    y_test = dataset.y[test_idx]

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    model_config = ModelConfig()
    model = CRateAwareSOHNet(model_config).to(device)
    # Start the bounded sigmoid output near the training-label mean. This is
    # a training-only initialization (no validation/test labels are consulted).
    target_prior = float(np.clip(np.mean(y_train), 1e-4, 1.0 - 1e-4))
    output_bias = np.log(target_prior / (1.0 - target_prior))
    with torch.no_grad():
        model.regression_head[-2].bias.fill_(float(output_bias))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_path = output_path / "best_model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_X)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                val_losses.append(float(loss_function(model(batch_X), batch_y).cpu().item()))

        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(val_losses))
        history.append(
            {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": validation_loss}
        )
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_mse={train_loss:.6f} | val_mse={validation_loss:.6f}"
        )

        if validation_loss < best_val_loss - 1e-8:
            best_val_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "scaler_mean": torch.tensor(scaler_mean),
                    "scaler_scale": torch.tensor(scaler_scale),
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val_loss,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping: validation loss did not improve for {patience} epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_predictions = _predict(model, X_test, device, batch_size)
    validation_predictions = _predict(model, X_val, device, batch_size)
    test_metrics = regression_metrics(y_test, test_predictions)
    validation_metrics = regression_metrics(y_val, validation_predictions)

    result = {
        "device": str(device),
        "sample_count": int(dataset.X.shape[0]),
        "train_samples": int(len(train_idx)),
        "validation_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "unique_cells": int(np.unique(dataset.groups).size),
        "best_epoch": int(best_epoch),
        "best_validation_mse": float(best_val_loss),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_metrics_are_from_synthetic_data": bool(
            np.all(np.char.startswith(dataset.groups.astype(str), "synthetic_cell_"))
        ),
    }
    (output_path / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output_path / "run_config.json").write_text(
        json.dumps(
            {
                "epochs_requested": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "patience": patience,
                "seed": seed,
                "model": model_config.to_dict(),
            },
            indent=2,
        )
        + "\n"
    )
    with (output_path / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "train_loss", "validation_loss"))
        writer.writeheader()
        writer.writerows(history)

    prediction_frame = {
        "cell_group": dataset.groups[test_idx],
        "c_rate": dataset.c_rate[test_idx],
        "actual_soh": y_test,
        "predicted_soh": test_predictions,
        "absolute_error": np.abs(y_test - test_predictions),
    }
    import pandas as pd
    pd.DataFrame(prediction_frame).to_csv(output_path / "test_predictions.csv", index=False)

    _plot_history(history, output_path)
    _plot_predictions(y_test, test_predictions, output_path)
    _plot_error_by_rate(y_test, test_predictions, dataset.c_rate[test_idx], output_path)
    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))
    print(f"\nSaved artifacts to: {output_path.resolve()}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the C-rate-aware battery SOH model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Prepared NPZ dataset. When omitted, a synthetic demonstration dataset is generated.",
    )
    parser.add_argument("--cells", type=int, default=24, help="Synthetic cells when --data is omitted.")
    parser.add_argument(
        "--cycles-per-cell", type=int, default=25, help="Synthetic cycles per cell when --data is omitted."
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/demo"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.data:
        dataset = load_dataset(args.data)
        print(f"Loaded prepared dataset: {args.data} ({len(dataset.X)} sequences)")
    else:
        dataset = generate_synthetic_dataset(
            cells=args.cells,
            cycles_per_cell=args.cycles_per_cell,
            seed=args.seed,
        )
        print(
            "Generated synthetic demonstration data: "
            f"{len(dataset.X)} sequences across {np.unique(dataset.groups).size} cells."
        )
    train_model(
        dataset=dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
