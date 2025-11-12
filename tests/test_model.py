"""
Unit tests for MLX model.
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


def test_model_initialization():
    """Test model initialization."""
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        embedding_dim=64,
        hidden_dim=256,
        dropout_rate=0.5
    )
    
    assert model.n_continuous == 9
    assert model.n_categorical == 19
    assert model.hidden_dim == 256


def test_model_forward_pass():
    """Test model forward pass."""
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19)
    
    batch_size = 32
    continuous = mx.array(np.random.randn(batch_size, 9).astype(np.float32))
    categorical = mx.array(np.random.randn(batch_size, 19).astype(np.float32))
    
    output = model(continuous, categorical)
    
    assert output.shape == (batch_size, 4)


def test_model_eval_mode():
    """Test model evaluation mode (dropout disabled)."""
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19, dropout_rate=0.5)
    
    continuous = mx.array(np.random.randn(1, 9).astype(np.float32))
    categorical = mx.array(np.random.randn(1, 19).astype(np.float32))
    
    # Get predictions in eval mode
    pred1 = model.predict_with_dropout_disabled(continuous, categorical)
    pred2 = model.predict_with_dropout_disabled(continuous, categorical)
    
    # Should be identical (no dropout randomness)
    assert np.allclose(np.array(pred1), np.array(pred2), atol=1e-6)


def test_get_bounding_box():
    """Test bounding box conversion."""
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19)
    
    predictions = mx.array([0.01, -0.01, 0.05, 0.03])
    search_lat, search_lng = 48.1351, 11.5820
    
    bbox = model.get_bounding_box(predictions, search_lat, search_lng)
    lat_min, lng_min, lat_max, lng_max = bbox
    
    # Check it's a valid box
    assert lat_min < lat_max
    assert lng_min < lng_max
    
    # Check it's centered around search location
    assert abs(lat_min + lat_max) / 2 - search_lat < 0.1
    assert abs(lng_min + lng_max) / 2 - search_lng < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

