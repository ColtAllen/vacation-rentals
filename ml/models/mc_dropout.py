"""
Monte Carlo Dropout for uncertainty estimation.

Enables dropout during inference for epistemic uncertainty quantification.
"""
from typing import Tuple

import torch
import torch.nn as nn


class MCDropoutPredictor:
    """
    Monte Carlo Dropout predictor for uncertainty estimation.

    Keeps dropout enabled during inference and runs multiple forward passes
    to estimate prediction uncertainty.
    """

    def __init__(self, model: nn.Module, n_samples: int = 32):
        """
        Initialize MC Dropout predictor.

        Args:
            model: PyTorch model with dropout layers
            n_samples: Number of forward passes for MC Dropout
        """
        self.model = model
        self.n_samples = n_samples

    @torch.no_grad()
    def predict(
        self,
        continuous_features: torch.Tensor,
        categorical_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions using Monte Carlo Dropout.

        Args:
            continuous_features: Continuous input features (batch_size, n_continuous)
            categorical_features: Categorical input features (batch_size, n_categorical)

        Returns:
            (mean_predictions, std_predictions)
            Both have shape (batch_size, 4)
        """
        # Enable dropout
        self.model.train()

        predictions_list = []

        for _ in range(self.n_samples):
            # Forward pass with dropout enabled
            pred = self.model(continuous_features, categorical_features)
            predictions_list.append(pred)

        # Stack predictions: (n_samples, batch_size, 4)
        predictions_stacked = torch.stack(predictions_list, dim=0)

        # Compute mean and std across samples
        mean_predictions = predictions_stacked.mean(dim=0)
        std_predictions = predictions_stacked.std(dim=0)

        return mean_predictions, std_predictions

    @torch.no_grad()
    def predict_single(
        self,
        continuous_features: torch.Tensor,
        categorical_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make MC Dropout predictions for a single example.

        Args:
            continuous_features: Single example features (n_continuous,)
            categorical_features: Single example features (n_categorical,)

        Returns:
            (mean_prediction, std_prediction)
            Both have shape (4,)
        """
        # Add batch dimension
        continuous_batch = continuous_features.unsqueeze(0)
        categorical_batch = categorical_features.unsqueeze(0)

        # Get predictions
        mean_pred, std_pred = self.predict(continuous_batch, categorical_batch)

        # Remove batch dimension
        return mean_pred[0], std_pred[0]


def compute_uncertainty_metrics(predictions: torch.Tensor, std_predictions: torch.Tensor) -> dict:
    """
    Compute uncertainty-related metrics.

    Args:
        predictions: Mean predictions (batch_size, 4)
        std_predictions: Standard deviation predictions (batch_size, 4)

    Returns:
        Dictionary with uncertainty metrics
    """
    # Average uncertainty across all dimensions
    mean_uncertainty = float(std_predictions.mean())

    # Uncertainty per dimension
    lat_min_std = float(std_predictions[:, 0].mean())
    lng_min_std = float(std_predictions[:, 1].mean())
    lat_max_std = float(std_predictions[:, 2].mean())
    lng_max_std = float(std_predictions[:, 3].mean())

    # Coefficient of variation (std / mean) for area estimation
    # First compute predicted areas
    lat_diff = predictions[:, 2] - predictions[:, 0]
    lng_diff = predictions[:, 3] - predictions[:, 1]
    areas = torch.abs(lat_diff) * torch.abs(lng_diff)

    # Std of area (via propagation of uncertainty)
    # Simplification: sqrt(std^2_lat + std^2_lng)
    lat_diff_std = torch.sqrt(std_predictions[:, 0] ** 2 + std_predictions[:, 2] ** 2)
    lng_diff_std = torch.sqrt(std_predictions[:, 1] ** 2 + std_predictions[:, 3] ** 2)
    area_std = lat_diff_std * lng_diff + lat_diff * lng_diff_std

    # Coefficient of variation
    area_cv = area_std / (areas + 1e-8)
    mean_area_cv = float(area_cv.mean())

    # Max uncertainty (for identifying highly uncertain predictions)
    max_uncertainty = float(std_predictions.max())
    min_uncertainty = float(std_predictions.min())

    return {
        "mean_uncertainty": mean_uncertainty,
        "max_uncertainty": max_uncertainty,
        "min_uncertainty": min_uncertainty,
        "lat_min_std": lat_min_std,
        "lng_min_std": lng_min_std,
        "lat_max_std": lat_max_std,
        "lng_max_std": lng_max_std,
        "mean_area_cv": mean_area_cv,
    }


def uncertainty_based_sampling(
    std_predictions: torch.Tensor, n_samples: int = 10, strategy: str = "top_k"
) -> torch.Tensor:
    """
    Select samples based on uncertainty for active learning.

    Args:
        std_predictions: Standard deviation predictions (batch_size, 4)
        n_samples: Number of samples to select
        strategy: Sampling strategy ('top_k', 'proportional')

    Returns:
        Indices of selected samples (n_samples,)
    """
    # Compute overall uncertainty per sample
    uncertainty_scores = std_predictions.mean(dim=1)

    if strategy == "top_k":
        # Select top-k most uncertain samples
        _, indices = torch.topk(uncertainty_scores, k=min(n_samples, len(uncertainty_scores)))
        return indices

    elif strategy == "proportional":
        # Sample proportional to uncertainty
        probs = uncertainty_scores / (uncertainty_scores.sum() + 1e-8)
        indices = torch.multinomial(probs, num_samples=min(n_samples, len(probs)))
        return indices

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


if __name__ == "__main__":
    """Test MC Dropout predictor."""
    import sys
    from pathlib import Path

    # Add ml to path
    ml_path = Path(__file__).parents[1]
    sys.path.insert(0, str(ml_path))

    from models.location_model import LocationRetrievalModel

    print("Testing MC Dropout Predictor (PyTorch)...")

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

    # Uncertainty metrics
    print("\n2. Uncertainty metrics:")
    metrics = compute_uncertainty_metrics(mean_pred, std_pred)
    for key, value in metrics.items():
        print(f"   {key}: {value:.6f}")

    # Test single prediction
    print("\n3. Single prediction:")
    single_continuous = torch.randn(9)
    single_categorical = torch.randn(19)
    mean_single, std_single = predictor.predict_single(single_continuous, single_categorical)
    print(f"   Mean: {mean_single}")
    print(f"   Std: {std_single}")

    # Uncertainty-based sampling
    print("\n4. Uncertainty-based sampling:")
    indices = uncertainty_based_sampling(std_pred, n_samples=5, strategy="top_k")
    print(f"   Top-5 uncertain samples: {indices}")
    print(f"   Their uncertainties: {std_pred[indices].mean(dim=1)}")

    print("\n✓ MC Dropout tests passed!")
