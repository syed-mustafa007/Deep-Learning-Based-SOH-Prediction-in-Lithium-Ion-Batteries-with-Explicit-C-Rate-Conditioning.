"""Dataset generation, CSV ingestion and group-aware splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .features import N_FEATURES, extract_multidomain_features

C_RATE_LEVELS = (0.5, 1.0, 1.5, 2.0)
SEQUENCE_LENGTH = 50
CSV_REQUIRED_COLUMNS = (
    "cell_id",
    "cycle_id",
    "time_s",
    "voltage_v",
    "current_a",
    "temperature_c",
    "c_rate",
    "soh",
)


@dataclass
class SequenceDataset:
    """A collection of fixed-size battery sequences."""

    X: np.ndarray
    y: np.ndarray | None
    c_rate: np.ndarray
    groups: np.ndarray

    def validate(self, require_targets: bool = True) -> None:
        if self.X.ndim != 3 or self.X.shape[1] != N_FEATURES:
            raise ValueError(f"X must have shape (samples, {N_FEATURES}, sequence_length)")
        if self.X.shape[2] < 8:
            raise ValueError("sequence length must be at least 8")
        n_samples = self.X.shape[0]
        if n_samples == 0:
            raise ValueError("dataset is empty")
        if not np.isfinite(self.X).all():
            raise ValueError("X contains non-finite values")
        if self.c_rate.shape != (n_samples,) or not np.isfinite(self.c_rate).all():
            raise ValueError("c_rate must be a finite vector with one value per sample")
        if np.any(self.c_rate <= 0):
            raise ValueError("C-rate values must be positive")
        if self.groups.shape != (n_samples,):
            raise ValueError("groups must have one cell/group identifier per sample")
        if any(not str(group).strip() for group in self.groups):
            raise ValueError("groups must contain non-empty cell/group identifiers")
        if self.y is None:
            if require_targets:
                raise ValueError("y must contain one SOH target per sample")
        else:
            if self.y.shape != (n_samples,):
                raise ValueError("y must contain one SOH target per sample")
            if not np.isfinite(self.y).all():
                raise ValueError("y contains non-finite values")
            if np.any((self.y < 0.0) | (self.y > 1.0)):
                raise ValueError("SOH targets must be normalized to the range [0, 1]")


def generate_synthetic_dataset(
    cells: int = 24,
    cycles_per_cell: int = 25,
    seed: int = 42,
    sequence_length: int = SEQUENCE_LENGTH,
) -> SequenceDataset:
    """Generate a deterministic demonstration dataset, not experimental data.

    The simulator creates voltage/current/temperature profiles with a latent
    SOH trend and explicit C-rate stress. It is intended for software testing,
    tutorials and pipeline validation only.
    """
    if cells < 5:
        raise ValueError("at least 5 cells are recommended for group-wise splitting")
    if cycles_per_cell < 3:
        raise ValueError("cycles_per_cell must be at least 3")
    if sequence_length < 8:
        raise ValueError("sequence_length must be at least 8")

    rng = np.random.default_rng(seed)
    time_axis = np.linspace(0.0, 1.0, sequence_length, dtype=np.float64)
    feature_rows: list[np.ndarray] = []
    targets: list[float] = []
    rates: list[float] = []
    cell_groups: list[str] = []

    for cell_index in range(cells):
        initial_soh = rng.uniform(0.975, 1.0)
        base_degradation = rng.uniform(0.0025, 0.0050)
        cell_phase = rng.uniform(0.0, 2.0 * np.pi)

        for cycle_index in range(cycles_per_cell):
            c_rate = float(rng.choice(C_RATE_LEVELS))
            stress_factor = 1.0 + 0.18 * (c_rate - 1.0)
            soh = initial_soh - base_degradation * cycle_index * stress_factor
            soh += rng.normal(0.0, 0.0025)
            soh = float(np.clip(soh, 0.55, 1.0))

            phase = cell_phase + rng.uniform(-0.25, 0.25)
            voltage = (
                3.00
                + 1.10 * soh
                - 0.075 * (c_rate - 1.0)
                - 0.035 * time_axis
                + 0.025 * np.sin(2.0 * np.pi * (1.0 + 0.15 * c_rate) * time_axis + phase)
                + 0.010 * np.sin(6.0 * np.pi * time_axis + 0.5 * phase)
                + rng.normal(0.0, 0.008, sequence_length)
            )
            current = (
                c_rate * (1.0 - 0.15 * (1.0 - soh))
                + 0.08 * c_rate * np.sin(4.0 * np.pi * time_axis + phase)
                + 0.015 * np.cos(8.0 * np.pi * time_axis)
                + rng.normal(0.0, 0.012, sequence_length)
            )
            temperature = (
                25.0
                + 4.5 * c_rate
                + 10.0 * (1.0 - soh)
                + 1.4 * time_axis
                + 0.35 * np.sin(2.0 * np.pi * time_axis + phase)
                + rng.normal(0.0, 0.16, sequence_length)
            )

            signals = np.vstack((voltage, current, temperature))
            feature_rows.append(extract_multidomain_features(signals, c_rate))
            targets.append(soh)
            rates.append(c_rate)
            cell_groups.append(f"synthetic_cell_{cell_index:03d}")

    dataset = SequenceDataset(
        X=np.stack(feature_rows).astype(np.float32),
        y=np.asarray(targets, dtype=np.float32),
        c_rate=np.asarray(rates, dtype=np.float32),
        groups=np.asarray(cell_groups, dtype=str),
    )
    dataset.validate()
    return dataset


def _resample_signal(time_values: np.ndarray, values: np.ndarray, length: int) -> np.ndarray:
    """Interpolate a cycle's sensor readings onto a fixed-size time grid."""
    order = np.argsort(time_values)
    time_values = np.asarray(time_values[order], dtype=np.float64)
    values = np.asarray(values[order], dtype=np.float64)
    unique_time, unique_indices = np.unique(time_values, return_index=True)
    values = values[unique_indices]
    if unique_time.size < 2:
        raise ValueError("each cell/cycle group needs at least two distinct time values")
    target_time = np.linspace(unique_time[0], unique_time[-1], length)
    return np.interp(target_time, unique_time, values)


def dataset_from_csv(path: str | Path, sequence_length: int = SEQUENCE_LENGTH) -> SequenceDataset:
    """Convert long-form sensor CSV data into 43-channel sequence samples.

    Required columns: cell_id, cycle_id, time_s, voltage_v, current_a,
    temperature_c, c_rate and soh. One sample is created for each cell/cycle.
    SOH and C-rate are averaged within each group.
    """
    csv_path = Path(path)
    frame = pd.read_csv(csv_path)
    missing = [column for column in CSV_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")
    if frame.empty:
        raise ValueError("input CSV contains no rows")
    if frame[["cell_id", "cycle_id"]].isna().any().any():
        raise ValueError("cell_id and cycle_id must be present on every CSV row")

    numeric_columns = (
        "time_s",
        "voltage_v",
        "current_a",
        "temperature_c",
        "c_rate",
        "soh",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(numeric_columns)].isna().any().any():
        raise ValueError("numeric CSV columns must not contain blank or non-numeric values")

    features: list[np.ndarray] = []
    targets: list[float] = []
    rates: list[float] = []
    groups: list[str] = []

    for (cell_id, _cycle_id), group in frame.groupby(["cell_id", "cycle_id"], sort=True):
        time_values = group["time_s"].to_numpy(dtype=np.float64)
        voltage = _resample_signal(time_values, group["voltage_v"].to_numpy(), sequence_length)
        current = _resample_signal(time_values, group["current_a"].to_numpy(), sequence_length)
        temperature = _resample_signal(time_values, group["temperature_c"].to_numpy(), sequence_length)
        c_rate = float(group["c_rate"].mean())
        soh = float(group["soh"].mean())
        if c_rate <= 0:
            raise ValueError(f"C-rate must be positive for cell {cell_id!r}")
        if not 0.0 <= soh <= 1.0:
            raise ValueError(f"SOH must be normalized to [0, 1] for cell {cell_id!r}")

        features.append(
            extract_multidomain_features(
                np.vstack((voltage, current, temperature)), c_rate=c_rate
            )
        )
        targets.append(soh)
        rates.append(c_rate)
        groups.append(str(cell_id))

    dataset = SequenceDataset(
        X=np.stack(features).astype(np.float32),
        y=np.asarray(targets, dtype=np.float32),
        c_rate=np.asarray(rates, dtype=np.float32),
        groups=np.asarray(groups, dtype=str),
    )
    dataset.validate()
    return dataset


def save_dataset(dataset: SequenceDataset, path: str | Path) -> None:
    """Save dataset arrays as a compressed NumPy archive."""
    dataset.validate(require_targets=dataset.y is not None)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "X": dataset.X.astype(np.float32),
        "c_rate": dataset.c_rate.astype(np.float32),
        "groups": dataset.groups.astype(str),
    }
    if dataset.y is not None:
        payload["y"] = dataset.y.astype(np.float32)
    np.savez_compressed(output, **payload)


def load_dataset(path: str | Path) -> SequenceDataset:
    """Load a prepared NPZ dataset without allowing pickle deserialization."""
    with np.load(Path(path), allow_pickle=False) as archive:
        required = {"X", "c_rate", "groups"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"NPZ file is missing required array(s): {', '.join(missing)}")
        dataset = SequenceDataset(
            X=np.asarray(archive["X"], dtype=np.float32),
            y=np.asarray(archive["y"], dtype=np.float32) if "y" in archive.files else None,
            c_rate=np.asarray(archive["c_rate"], dtype=np.float32),
            groups=np.asarray(archive["groups"]).astype(str),
        )
    dataset.validate(require_targets=dataset.y is not None)
    return dataset


def groupwise_split(
    groups: Iterable[str] | np.ndarray,
    seed: int = 42,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample indices by cell/group, preventing cell-level leakage."""
    group_array = np.asarray(list(groups)).astype(str)
    unique_groups = np.unique(group_array)
    if unique_groups.size < 5:
        raise ValueError("group-wise train/validation/test splitting requires at least 5 groups")
    if not (0.0 < test_fraction < 1.0 and 0.0 < validation_fraction < 1.0):
        raise ValueError("split fractions must be between 0 and 1")
    if test_fraction + validation_fraction >= 1.0:
        raise ValueError("test and validation fractions must sum to less than 1")

    indices = np.arange(group_array.size)
    first_split = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_val_idx, test_idx = next(first_split.split(indices, groups=group_array))
    relative_val_fraction = validation_fraction / (1.0 - test_fraction)
    second_split = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_fraction, random_state=seed + 1
    )
    train_rel, val_rel = next(
        second_split.split(train_val_idx, groups=group_array[train_val_idx])
    )
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    train_groups = set(group_array[train_idx])
    val_groups = set(group_array[val_idx])
    test_groups = set(group_array[test_idx])
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("group leakage detected in split")
    return train_idx, val_idx, test_idx
