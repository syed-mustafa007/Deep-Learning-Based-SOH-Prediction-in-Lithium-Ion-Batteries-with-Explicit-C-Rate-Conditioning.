import numpy as np
import pytest

from soh_prediction.features import extract_multidomain_features


def test_feature_extractor_returns_43_channels() -> None:
    time = np.linspace(0.0, 1.0, 50)
    signals = np.vstack(
        (
            3.7 + 0.05 * np.sin(2 * np.pi * time),
            1.0 + 0.1 * np.cos(2 * np.pi * time),
            30.0 + 0.5 * time,
        )
    )
    features = extract_multidomain_features(signals, c_rate=1.0)
    assert features.shape == (43, 50)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.allclose(features[-1], 1.0)


def test_feature_extractor_rejects_invalid_c_rate() -> None:
    signals = np.ones((3, 50))
    with pytest.raises(ValueError, match="c_rate"):
        extract_multidomain_features(signals, c_rate=0.0)


def test_feature_extractor_rejects_short_sequences() -> None:
    with pytest.raises(ValueError, match="at least 8"):
        extract_multidomain_features(np.ones((3, 7)), c_rate=1.0)
