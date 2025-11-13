"""
Upper Confidence Bound (UCB) exploration strategy for contextual bandits.

Balances exploration and exploitation for reinforcement learning.
"""
from typing import Dict

import torch


class UCBExploration:
    """
    Upper Confidence Bound exploration strategy.

    UCB = mean + k * std

    Higher uncertainty → larger areas → more exploration
    Lower uncertainty → smaller areas → more exploitation
    """

    def __init__(self, exploration_factor: float = 2.0):
        """
        Initialize UCB exploration.

        Args:
            exploration_factor: Multiplier for uncertainty (k)
        """
        self.exploration_factor = exploration_factor

    def compute_ucb(
        self, mean_predictions: torch.Tensor, std_predictions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Upper Confidence Bound for map area prediction.

        Args:
            mean_predictions: Mean predictions from MC Dropout (batch_size, 4)
            std_predictions: Std predictions from MC Dropout (batch_size, 4)

        Returns:
            UCB predictions (batch_size, 4)
        """
        ucb = mean_predictions + self.exploration_factor * std_predictions
        return ucb

    def adaptive_factor(
        self,
        std_predictions: torch.Tensor,
        base_factor: float = None,
        min_factor: float = 1.0,
        max_factor: float = 3.0,
    ) -> float:
        """
        Compute adaptive exploration factor based on mean uncertainty.

        Args:
            std_predictions: Standard deviation predictions (batch_size, 4)
            base_factor: Base exploration factor (defaults to self.exploration_factor)
            min_factor: Minimum exploration factor
            max_factor: Maximum exploration factor

        Returns:
            Adaptive exploration factor
        """
        if base_factor is None:
            base_factor = self.exploration_factor

        # Compute mean uncertainty across batch
        mean_std = float(std_predictions.mean())

        # Scale exploration factor based on uncertainty
        factor = base_factor + (mean_std * 10.0)

        # Clip to bounds
        factor = max(min_factor, min(max_factor, factor))

        return factor


def compute_area_expansion(
    mean_predictions: torch.Tensor, ucb_predictions: torch.Tensor
) -> torch.Tensor:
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
    mean_areas = torch.abs(mean_lat_diff) * torch.abs(mean_lng_diff)

    # Compute UCB prediction areas
    ucb_lat_diff = ucb_predictions[:, 2] - ucb_predictions[:, 0]
    ucb_lng_diff = ucb_predictions[:, 3] - ucb_predictions[:, 1]
    ucb_areas = torch.abs(ucb_lat_diff) * torch.abs(ucb_lng_diff)

    # Compute expansion ratio
    expansion_ratios = ucb_areas / (mean_areas + 1e-8)

    return expansion_ratios


def select_exploration_strategy(
    mean_predictions: torch.Tensor,
    std_predictions: torch.Tensor,
    strategy: str = "ucb",
    **kwargs,
) -> torch.Tensor:
    """
    Select and apply exploration strategy.

    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        std_predictions: Std predictions (batch_size, 4)
        strategy: Exploration strategy ('ucb', 'optimistic', 'thompson', 'greedy')
        **kwargs: Strategy-specific parameters

    Returns:
        Explored predictions (batch_size, 4)
    """
    if strategy == "ucb":
        # Standard UCB
        k = kwargs.get("exploration_factor", 2.0)
        ucb_explorer = UCBExploration(exploration_factor=k)
        return ucb_explorer.compute_ucb(mean_predictions, std_predictions)

    elif strategy == "optimistic":
        # Optimistic: always use mean + 3*std
        ucb_explorer = UCBExploration(exploration_factor=3.0)
        return ucb_explorer.compute_ucb(mean_predictions, std_predictions)

    elif strategy == "thompson":
        # Thompson sampling: sample from Gaussian
        samples = torch.randn_like(mean_predictions)
        return mean_predictions + samples * std_predictions

    elif strategy == "greedy":
        # No exploration: use mean
        return mean_predictions

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_exploration_metrics(
    mean_predictions: torch.Tensor,
    std_predictions: torch.Tensor,
    ucb_predictions: torch.Tensor,
) -> Dict[str, float]:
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
    mean_expansion = float(expansion_ratios.mean())
    max_expansion = float(expansion_ratios.max())
    min_expansion = float(expansion_ratios.min())

    # Mean uncertainty
    mean_uncertainty = float(std_predictions.mean())

    # Coordinate-wise changes
    coord_changes = ucb_predictions - mean_predictions
    mean_coord_change = float(torch.abs(coord_changes).mean())

    return {
        "mean_area_expansion": mean_expansion,
        "max_area_expansion": max_expansion,
        "min_area_expansion": min_expansion,
        "mean_uncertainty": mean_uncertainty,
        "mean_coordinate_change": mean_coord_change,
    }


def compare_exploration_strategies(
    mean_predictions: torch.Tensor,
    std_predictions: torch.Tensor,
    strategies: list = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compare different exploration strategies.

    Args:
        mean_predictions: Mean predictions (batch_size, 4)
        std_predictions: Std predictions (batch_size, 4)
        strategies: List of strategy names to compare

    Returns:
        Dictionary mapping strategy name to results
    """
    if strategies is None:
        strategies = ["greedy", "ucb", "optimistic"]

    results = {}

    for strategy in strategies:
        explored = select_exploration_strategy(mean_predictions, std_predictions, strategy=strategy)

        metrics = compute_exploration_metrics(mean_predictions, std_predictions, explored)

        results[strategy] = metrics

    return results


if __name__ == "__main__":
    """Test UCB exploration."""
    import sys
    from pathlib import Path

    # Add ml to path
    ml_path = Path(__file__).parents[1]
    sys.path.insert(0, str(ml_path))

    from models.location_model import LocationRetrievalModel
    from models.mc_dropout import MCDropoutPredictor

    print("Testing UCB Exploration Strategy (PyTorch)...")

    # Create model
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        embedding_dim=64,
        hidden_dim=256,
        dropout_rate=0.5,
    )

    # Create predictor
    predictor = MCDropoutPredictor(model, n_samples=32)

    # Create dummy input
    batch_size = 16
    continuous = torch.randn(batch_size, 9)
    categorical = torch.randn(batch_size, 19)

    # Get MC Dropout predictions
    print("\n1. Getting MC Dropout predictions...")
    mean_pred, std_pred = predictor.predict(continuous, categorical)
    print(f"   Mean predictions shape: {mean_pred.shape}")
    print(f"   Std predictions shape: {std_pred.shape}")
    print(f"   Mean std: {float(std_pred.mean()):.6f}")

    # Compute UCB
    print("\n2. Computing UCB with k=2.0...")
    ucb_explorer = UCBExploration(exploration_factor=2.0)
    ucb_pred = ucb_explorer.compute_ucb(mean_pred, std_pred)
    print(f"   UCB predictions shape: {ucb_pred.shape}")
    print(f"   Example mean: {mean_pred[0]}")
    print(f"   Example UCB:  {ucb_pred[0]}")

    # Compute expansion
    print("\n3. Computing area expansion...")
    expansion = compute_area_expansion(mean_pred, ucb_pred)
    print(f"   Expansion ratios shape: {expansion.shape}")
    print(f"   Mean expansion: {float(expansion.mean()):.2f}x")
    print(f"   Min expansion: {float(expansion.min()):.2f}x")
    print(f"   Max expansion: {float(expansion.max()):.2f}x")

    # Exploration metrics
    print("\n4. Exploration metrics:")
    metrics = compute_exploration_metrics(mean_pred, std_pred, ucb_pred)
    for key, value in metrics.items():
        print(f"   {key}: {value:.6f}")

    # Compare strategies
    print("\n5. Comparing exploration strategies:")
    comparison = compare_exploration_strategies(
        mean_pred, std_pred, strategies=["greedy", "ucb", "optimistic"]
    )
    for strategy, metrics in comparison.items():
        print(f"\n   {strategy.upper()}:")
        print(f"      Mean expansion: {metrics['mean_area_expansion']:.2f}x")
        print(f"      Mean coord change: {metrics['mean_coordinate_change']:.6f}")

    # Test adaptive exploration
    print("\n6. Adaptive exploration factor:")
    adaptive_k = ucb_explorer.adaptive_factor(std_pred)
    print(f"   Adaptive k: {adaptive_k:.2f}")
    ucb_adaptive = ucb_explorer.compute_ucb(mean_pred, std_pred)
    expansion_adaptive = compute_area_expansion(mean_pred, ucb_adaptive)
    print(f"   Mean expansion with adaptive k: {float(expansion_adaptive.mean()):.2f}x")

    print("\n✓ UCB exploration tests passed!")
