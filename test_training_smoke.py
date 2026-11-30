import json

from soh_prediction.dataset import generate_synthetic_dataset
from soh_prediction.train import train_model


def test_one_epoch_training_smoke(tmp_path) -> None:
    dataset = generate_synthetic_dataset(cells=10, cycles_per_cell=3, seed=9)
    result = train_model(
        dataset,
        output_dir=tmp_path / "run",
        epochs=1,
        batch_size=16,
        learning_rate=1e-4,
        patience=1,
        seed=9,
        device_name="cpu",
    )
    run_dir = tmp_path / "run"
    assert (run_dir / "best_model.pt").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "test_predictions.csv").is_file()
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved["best_epoch"] == 1
    assert "RMSE" in result["test_metrics"]
