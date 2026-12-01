import numpy as np
import pandas as pd
import pytest

from soh_prediction.dataset import (
    SequenceDataset,
    dataset_from_csv,
    generate_synthetic_dataset,
    groupwise_split,
    load_dataset,
    save_dataset,
)


def test_synthetic_dataset_shape_and_reproducibility() -> None:
    first = generate_synthetic_dataset(cells=8, cycles_per_cell=4, seed=7)
    second = generate_synthetic_dataset(cells=8, cycles_per_cell=4, seed=7)
    assert first.X.shape == (32, 43, 50)
    assert first.y.shape == (32,)
    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)
    assert set(np.unique(first.c_rate)).issubset({0.5, 1.0, 1.5, 2.0})


def test_groupwise_split_has_no_cell_overlap() -> None:
    data = generate_synthetic_dataset(cells=12, cycles_per_cell=4, seed=2)
    train, validation, test = groupwise_split(data.groups, seed=2)
    group_sets = [set(data.groups[idx]) for idx in (train, validation, test)]
    assert not (group_sets[0] & group_sets[1])
    assert not (group_sets[0] & group_sets[2])
    assert not (group_sets[1] & group_sets[2])


def test_npz_roundtrip(tmp_path) -> None:
    original = generate_synthetic_dataset(cells=6, cycles_per_cell=3, seed=3)
    target = tmp_path / "dataset.npz"
    save_dataset(original, target)
    restored = load_dataset(target)
    assert np.allclose(original.X, restored.X)
    assert np.allclose(original.y, restored.y)
    assert np.array_equal(original.groups, restored.groups)


def test_dataset_validation_rejects_wrong_channel_count() -> None:
    data = SequenceDataset(
        X=np.zeros((4, 42, 50), dtype=np.float32),
        y=np.ones(4, dtype=np.float32),
        c_rate=np.ones(4, dtype=np.float32),
        groups=np.array(["a", "b", "c", "d"]),
    )
    with pytest.raises(ValueError, match="43"):
        data.validate()


def test_csv_converter_groups_each_cell_cycle(tmp_path) -> None:
    rows = []
    for cell in range(6):
        for cycle in range(2):
            for point in range(24):
                t = point / 23
                rows.append(
                    {
                        "cell_id": f"cell_{cell}",
                        "cycle_id": cycle,
                        "time_s": float(point),
                        "voltage_v": 3.5 + 0.1 * t - 0.001 * cycle,
                        "current_a": 1.0 + 0.1 * np.sin(t * np.pi),
                        "temperature_c": 28.0 + 2.0 * t,
                        "c_rate": 1.0,
                        "soh": 0.98 - 0.01 * cycle,
                    }
                )
    csv_path = tmp_path / "sensors.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    dataset = dataset_from_csv(csv_path)
    assert dataset.X.shape == (12, 43, 50)
    assert len(np.unique(dataset.groups)) == 6
    assert np.allclose(dataset.y[:2], [0.98, 0.97])
