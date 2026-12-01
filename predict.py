"""Run inference using a checkpoint produced by ``soh_prediction.train``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import regression_metrics
from .model import CRateAwareSOHNet, ModelConfig


def predict_npz(checkpoint_path: str | Path, input_path: str | Path, output_path: str | Path) -> dict:
    with np.load(input_path, allow_pickle=False) as archive:
        if "X" not in archive.files:
            raise ValueError("input NPZ must contain an X array")
        X = np.asarray(archive["X"], dtype=np.float32)
        c_rate = (
            np.asarray(archive["c_rate"], dtype=np.float32)
            if "c_rate" in archive.files
            else np.full(X.shape[0], np.nan, dtype=np.float32)
        )
        actual = np.asarray(archive["y"], dtype=np.float32) if "y" in archive.files else None

    if X.ndim != 3 or X.shape[1] != 43:
        raise ValueError("X must have shape (samples, 43, sequence_length)")
    if c_rate.shape != (X.shape[0],):
        raise ValueError("c_rate must have one value per input sequence")
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config_data = checkpoint.get("model_config", {})
    if "conv_channels" in config_data:
        config_data["conv_channels"] = tuple(config_data["conv_channels"])
    config = ModelConfig(**config_data)
    model = CRateAwareSOHNet(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = checkpoint["scaler_mean"].cpu().numpy().reshape(1, -1, 1)
    scale = checkpoint["scaler_scale"].cpu().numpy().reshape(1, -1, 1)
    X_scaled = (X - mean) / np.where(scale < 1e-6, 1.0, scale)
    with torch.no_grad():
        predictions = model(torch.from_numpy(X_scaled).to(device)).cpu().numpy()

    result = pd.DataFrame(
        {
            "sample_index": np.arange(X.shape[0]),
            "c_rate": c_rate,
            "predicted_soh": predictions,
        }
    )
    metrics = None
    if actual is not None:
        if actual.shape != predictions.shape:
            raise ValueError("y must have one target per input sequence")
        result["actual_soh"] = actual
        result["absolute_error"] = np.abs(actual - predictions)
        metrics = regression_metrics(actual, predictions)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    summary = {"output_csv": str(output), "samples": int(X.shape[0]), "metrics": metrics}
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict SOH from a prepared sequence NPZ file.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="NPZ file containing X and optional c_rate/y arrays")
    parser.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = parser.parse_args()
    predict_npz(args.checkpoint, args.input, args.output)


if __name__ == "__main__":
    main()
