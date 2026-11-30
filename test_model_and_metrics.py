import numpy as np
import pytest
import torch

from soh_prediction.metrics import regression_metrics
from soh_prediction.model import CRateAwareSOHNet


def test_model_output_shape_and_range() -> None:
    torch.manual_seed(1)
    model = CRateAwareSOHNet()
    inputs = torch.randn(4, 43, 50)
    output = model(inputs)
    assert output.shape == (4,)
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)


def test_model_rejects_wrong_input_channels() -> None:
    model = CRateAwareSOHNet()
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(2, 42, 50))


def test_regression_metrics_known_values() -> None:
    result = regression_metrics(np.array([1.0, 0.0, 0.5]), np.array([0.9, 0.1, 0.5]))
    assert result["MAE"] == pytest.approx(0.0666666667)
    assert result["RMSE"] == pytest.approx(np.sqrt(0.02 / 3))
    assert result["R2"] == pytest.approx(0.96)
