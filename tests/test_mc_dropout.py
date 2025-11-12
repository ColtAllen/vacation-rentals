"""
Unit tests for Monte Carlo Dropout.
"""
import pytest
import mlx.core as mx
import numpy as np
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from models.location_model import LocationRetrievalModel
from models.mc_dropout import mc_dropout_predict, compute_uncertainty_metrics


def test_mc_dropout_predict():
    """Test MC Dropout prediction."""
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19, dropout_rate=0.5)
    
    batch_size = 16
    continuous = mx.array(np.random.randn(batch_size, 9).astype(np.float32))
    categorical = mx.array(np.random.randn(batch_size, 19).astype(np.float32))
    
    mean_pred, std_pred = mc_dropout_predict(model, continuous, categorical, n_samples=32)
    
    # Check shapes
    assert mean_pred.shape == (batch_size, 4)
    assert std_pred.shape == (batch_size, 4)
    
    # Std should be positive
    assert np.all(np.array(std_pred) >= 0)


def test_mc_dropout_variability():
    """Test that MC Dropout produces variable predictions."""
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19, dropout_rate=0.5)
    
    continuous = mx.array(np.random.randn(1, 9).astype(np.float32))
    categorical = mx.array(np.random.randn(1, 19).astype(np.float32))
    
    mean_pred, std_pred = mc_dropout_predict(model, continuous, categorical, n_samples=32)
    
    # Should have some uncertainty (std > 0)
    assert np.any(np.array(std_pred) > 0)


def test_compute_uncertainty_metrics():
    """Test uncertainty metrics computation."""
    batch_size = 16
    predictions = mx.array(np.random.randn(batch_size, 4).astype(np.float32))
    std_predictions = mx.array(np.abs(np.random.randn(batch_size, 4).astype(np.float32)))
    
    metrics = compute_uncertainty_metrics(predictions, std_predictions)
    
    assert 'mean_uncertainty' in metrics
    assert 'lat_min_std' in metrics
    assert 'mean_area' in metrics
    
    # All metrics should be finite
    assert all(np.isfinite(v) for v in metrics.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

