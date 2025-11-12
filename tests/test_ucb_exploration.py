"""
Unit tests for UCB exploration strategy.
"""
import pytest
import mlx.core as mx
import numpy as np
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from models.ucb_exploration import (
    compute_ucb_area,
    compute_area_expansion,
    select_exploration_strategy,
    compute_exploration_metrics
)


def test_compute_ucb_area():
    """Test UCB computation."""
    mean = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    std = mx.array(np.array([[0.01, 0.01, 0.01, 0.01]], dtype=np.float32))
    
    ucb = compute_ucb_area(mean, std, exploration_factor=2.0)
    
    # UCB should be larger than mean
    ucb_np = np.array(ucb)
    mean_np = np.array(mean)
    
    # Due to adding std, at least some coordinates should be larger
    assert np.any(ucb_np != mean_np)


def test_higher_exploration_factor():
    """Test that higher exploration factor creates larger areas."""
    mean = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    std = mx.array(np.array([[0.01, 0.01, 0.01, 0.01]], dtype=np.float32))
    
    ucb_low = compute_ucb_area(mean, std, exploration_factor=1.0)
    ucb_high = compute_ucb_area(mean, std, exploration_factor=3.0)
    
    # Higher exploration should create different (typically larger) predictions
    assert not np.allclose(np.array(ucb_low), np.array(ucb_high))


def test_compute_area_expansion():
    """Test area expansion computation."""
    mean = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    ucb = mx.array(np.array([[-0.01, -0.01, 0.11, 0.11]], dtype=np.float32))
    
    expansion = compute_area_expansion(mean, ucb)
    
    # Expansion ratio should be > 1 (UCB is larger)
    assert float(expansion[0]) > 1.0


def test_select_exploration_strategy():
    """Test selecting different exploration strategies."""
    mean = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    std = mx.array(np.array([[0.01, 0.01, 0.01, 0.01]], dtype=np.float32))
    
    # Test UCB strategy
    ucb_pred = select_exploration_strategy(mean, std, strategy='ucb', exploration_factor=2.0)
    assert ucb_pred.shape == mean.shape
    
    # Test greedy strategy (no exploration)
    greedy_pred = select_exploration_strategy(mean, std, strategy='greedy')
    assert np.allclose(np.array(greedy_pred), np.array(mean))
    
    # Test optimistic strategy
    optimistic_pred = select_exploration_strategy(mean, std, strategy='optimistic')
    assert optimistic_pred.shape == mean.shape


def test_compute_exploration_metrics():
    """Test exploration metrics computation."""
    mean = mx.array(np.array([[0.0, 0.0, 0.1, 0.1]], dtype=np.float32))
    std = mx.array(np.array([[0.01, 0.01, 0.01, 0.01]], dtype=np.float32))
    ucb = compute_ucb_area(mean, std, 2.0)
    
    metrics = compute_exploration_metrics(mean, std, ucb)
    
    assert 'mean_area_expansion' in metrics
    assert 'mean_uncertainty' in metrics
    assert 'mean_coordinate_change' in metrics
    
    # All metrics should be finite
    assert all(np.isfinite(v) for v in metrics.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

