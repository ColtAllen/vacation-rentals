"""
Unit tests for loss functions.
"""
import pytest
import mlx.core as mx
import numpy as np
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from models.loss_functions import (
    location_retrieval_loss,
    containment_loss_only,
    compute_loss_components
)


def test_containment_loss():
    """Test containment loss (MSE)."""
    predictions = mx.array(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32))
    targets = mx.array(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32))
    
    loss = containment_loss_only(predictions, targets)
    
    # Perfect match should have zero loss
    assert float(loss) < 1e-6


def test_area_penalty():
    """Test that larger boxes have higher loss."""
    small_box = mx.array(np.array([[0.0, 0.0, 0.01, 0.01]], dtype=np.float32))
    large_box = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    targets = mx.array(np.array([[0.0, 0.0, 0.01, 0.01]], dtype=np.float32))
    
    loss_small = location_retrieval_loss(small_box, targets, w_area=1.0)
    loss_large = location_retrieval_loss(large_box, targets, w_area=1.0)
    
    # Larger box should have higher loss
    assert float(loss_large) > float(loss_small)


def test_validity_penalty():
    """Test validity penalty for invalid boxes."""
    valid_box = mx.array(np.array([[-0.01, -0.01, 0.01, 0.01]], dtype=np.float32))
    invalid_box = mx.array(np.array([[0.01, 0.01, -0.01, -0.01]], dtype=np.float32))
    targets = mx.array(np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    
    loss_valid = location_retrieval_loss(valid_box, targets, w_validity=10.0)
    loss_invalid = location_retrieval_loss(invalid_box, targets, w_validity=10.0)
    
    # Invalid box should have much higher loss
    assert float(loss_invalid) > float(loss_valid)


def test_compute_loss_components():
    """Test computing individual loss components."""
    predictions = mx.array(np.array([[0.0, 0.0, 0.05, 0.05]], dtype=np.float32))
    targets = mx.array(np.array([[0.0, 0.0, 0.01, 0.01]], dtype=np.float32))
    
    components = compute_loss_components(predictions, targets)
    
    assert 'containment_loss' in components
    assert 'area_penalty' in components
    assert 'validity_penalty' in components
    assert 'mean_area' in components
    
    # All should be non-negative
    assert all(v >= 0 for v in components.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

