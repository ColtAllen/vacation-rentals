"""
Upper Confidence Bound (UCB) exploration strategy for contextual bandits.
"""
import mlx.core as mx
import numpy as np
from typing import Tuple


def compute_ucb_area(
    mean_predictions: mx.array,
    std_predictions: mx.array,
    exploration_factor: float = 2.0
) -> mx.array:
    """
    Compute Upper Confidence Bound for map area prediction.
    
    UCB = mean + k * std
    
    Higher uncertainty → larger areas → more exploration
    Lower uncertainty → smaller areas → more exploitation
    
    Args:
        mean_predictions: Mean predictions from MC Dropout (batch_size, 4)
        std_predictions: Std predictions from MC Dropout (batch_size, 4)
        exploration_factor: Multiplier for uncertainty (k)
        
    Returns:
        UCB predictions (batch_size, 4)
    """
    ucb = mean_predictions + exploration_factor * std_predictions
    return ucb


def adaptive_exploration_factor(
    std_predictions: mx.array,
    base_factor: float = 2.0,
    min_factor: float = 1.0,
    max_factor: float = 3.0
) -> float:
    """
    Compute adaptive exploration factor based on mean uncertainty.
    
    High uncertainty → higher exploration factor
    Low uncertainty → lower exploration factor
    
    Args:
        std_predictions: Standard deviation predictions (batch_size, 4)
        base_factor: Base exploration factor
        min_factor: Minimum exploration factor
        max_factor: Maximum exploration factor
        
    Returns:
        Adaptive exploration factor
    """
    # Compute mean uncertainty across batch
    mean_std = float(mx.mean(std_predictions))
    
    # Scale exploration factor based on uncertainty
    # If uncertainty is high, use higher factor
    factor = base_factor + (mean_std * 10.0)  # Scale by 10 for typical coordinate scales
    
    # Clip to bounds
    factor = max(min_factor, min(max_factor, factor))
    
    return factor


def compute_area_expansion(
    mean_predictions: mx.array,
    ucb_predictions: mx.array
) -> mx.array:
    """
    Compute how much the area expanded due to exploration.
    
    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        ucb_predictions: UCB predictions (batch_size, 4)
        
    Returns:
        Expansion ratios (batch_size,)
    """
    # Compute mean prediction areas
    mean_lat_diff = mean_predictions[:, 2] - mean_predictions[:, 0]
    mean_lng_diff = mean_predictions[:, 3] - mean_predictions[:, 1]
    mean_areas = mx.abs(mean_lat_diff) * mx.abs(mean_lng_diff)
    
    # Compute UCB prediction areas
    ucb_lat_diff = ucb_predictions[:, 2] - ucb_predictions[:, 0]
    ucb_lng_diff = ucb_predictions[:, 3] - ucb_predictions[:, 1]
    ucb_areas = mx.abs(ucb_lat_diff) * mx.abs(ucb_lng_diff)
    
    # Compute expansion ratio
    expansion_ratios = ucb_areas / (mean_areas + 1e-8)
    
    return expansion_ratios


def select_exploration_strategy(
    mean_predictions: mx.array,
    std_predictions: mx.array,
    strategy: str = 'ucb',
    **kwargs
) -> mx.array:
    """
    Select and apply exploration strategy.
    
    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        std_predictions: Std predictions (batch_size, 4)
        strategy: Exploration strategy ('ucb', 'optimistic', 'thompson')
        **kwargs: Strategy-specific parameters
        
    Returns:
        Explored predictions (batch_size, 4)
    """
    if strategy == 'ucb':
        # Standard UCB
        k = kwargs.get('exploration_factor', 2.0)
        return compute_ucb_area(mean_predictions, std_predictions, k)
    
    elif strategy == 'optimistic':
        # Optimistic: always use mean + 3*std
        return compute_ucb_area(mean_predictions, std_predictions, 3.0)
    
    elif strategy == 'thompson':
        # Thompson sampling: sample from Gaussian
        samples = mx.random.normal(mean_predictions.shape)
        return mean_predictions + samples * std_predictions
    
    elif strategy == 'greedy':
        # No exploration: use mean
        return mean_predictions
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_exploration_metrics(
    mean_predictions: mx.array,
    std_predictions: mx.array,
    ucb_predictions: mx.array
) -> dict:
    """
    Compute metrics about exploration behavior.
    
    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        std_predictions: Std predictions (batch_size, 4)
        ucb_predictions: UCB predictions (batch_size, 4)
        
    Returns:
        Dictionary with exploration metrics
    """
    # Area expansion
    expansion_ratios = compute_area_expansion(mean_predictions, ucb_predictions)
    mean_expansion = float(mx.mean(expansion_ratios))
    max_expansion = float(mx.max(expansion_ratios))
    min_expansion = float(mx.min(expansion_ratios))
    
    # Mean uncertainty
    mean_uncertainty = float(mx.mean(std_predictions))
    
    # Coordinate-wise changes
    coord_changes = ucb_predictions - mean_predictions
    mean_coord_change = float(mx.mean(mx.abs(coord_changes)))
    
    return {
        'mean_area_expansion': mean_expansion,
        'max_area_expansion': max_expansion,
        'min_area_expansion': min_expansion,
        'mean_uncertainty': mean_uncertainty,
        'mean_coordinate_change': mean_coord_change,
    }


def compare_exploration_strategies(
    mean_predictions: mx.array,
    std_predictions: mx.array,
    strategies: list = ['greedy', 'ucb', 'optimistic']
) -> dict:
    """
    Compare different exploration strategies.
    
    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        std_predictions: Std predictions (batch_size, 4)
        strategies: List of strategy names to compare
        
    Returns:
        Dictionary mapping strategy name to results
    """
    results = {}
    
    for strategy in strategies:
        explored = select_exploration_strategy(
            mean_predictions,
            std_predictions,
            strategy=strategy
        )
        
        metrics = compute_exploration_metrics(
            mean_predictions,
            std_predictions,
            explored
        )
        
        results[strategy] = metrics
    
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add src to path
    src_path = Path(__file__).parents[1]
    sys.path.insert(0, str(src_path))
    
    from models.location_model import LocationRetrievalModel
    from models.mc_dropout import mc_dropout_predict
    
    print("Testing UCB Exploration Strategy...")
    
    # Create model
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19)
    
    # Create dummy input
    batch_size = 16
    continuous = mx.array(np.random.randn(batch_size, 9).astype(np.float32))
    categorical = mx.array(np.random.randn(batch_size, 19).astype(np.float32))
    
    # Get MC Dropout predictions
    print("\n1. Getting MC Dropout predictions...")
    mean_pred, std_pred = mc_dropout_predict(model, continuous, categorical, n_samples=32)
    print(f"   Mean predictions shape: {mean_pred.shape}")
    print(f"   Std predictions shape: {std_pred.shape}")
    print(f"   Mean std: {float(mx.mean(std_pred)):.6f}")
    
    # Compute UCB
    print("\n2. Computing UCB with k=2.0...")
    ucb_pred = compute_ucb_area(mean_pred, std_pred, exploration_factor=2.0)
    print(f"   UCB predictions shape: {ucb_pred.shape}")
    print(f"   Example mean: {mean_pred[0]}")
    print(f"   Example UCB:  {ucb_pred[0]}")
    
    # Compute expansion
    print("\n3. Computing area expansion...")
    expansion = compute_area_expansion(mean_pred, ucb_pred)
    print(f"   Expansion ratios shape: {expansion.shape}")
    print(f"   Mean expansion: {float(mx.mean(expansion)):.2f}x")
    print(f"   Min expansion: {float(mx.min(expansion)):.2f}x")
    print(f"   Max expansion: {float(mx.max(expansion)):.2f}x")
    
    # Exploration metrics
    print("\n4. Exploration metrics:")
    metrics = compute_exploration_metrics(mean_pred, std_pred, ucb_pred)
    for key, value in metrics.items():
        print(f"   {key}: {value:.6f}")
    
    # Compare strategies
    print("\n5. Comparing exploration strategies:")
    comparison = compare_exploration_strategies(
        mean_pred,
        std_pred,
        strategies=['greedy', 'ucb', 'optimistic']
    )
    for strategy, metrics in comparison.items():
        print(f"\n   {strategy.upper()}:")
        print(f"      Mean expansion: {metrics['mean_area_expansion']:.2f}x")
        print(f"      Mean coord change: {metrics['mean_coordinate_change']:.6f}")
    
    # Test adaptive exploration
    print("\n6. Adaptive exploration factor:")
    adaptive_k = adaptive_exploration_factor(std_pred)
    print(f"   Adaptive k: {adaptive_k:.2f}")
    ucb_adaptive = compute_ucb_area(mean_pred, std_pred, adaptive_k)
    expansion_adaptive = compute_area_expansion(mean_pred, ucb_adaptive)
    print(f"   Mean expansion with adaptive k: {float(mx.mean(expansion_adaptive)):.2f}x")
    
    print("\n✓ UCB exploration tests passed!")

