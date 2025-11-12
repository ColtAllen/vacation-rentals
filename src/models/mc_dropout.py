"""
Monte Carlo Dropout for uncertainty estimation.
"""
import mlx.core as mx
import numpy as np
from typing import Tuple


def mc_dropout_predict(
    model,
    continuous_features: mx.array,
    categorical_features: mx.array,
    n_samples: int = 32
) -> Tuple[mx.array, mx.array]:
    """
    Make predictions using Monte Carlo Dropout.
    
    Keep dropout enabled and run multiple forward passes to estimate
    prediction uncertainty.
    
    Args:
        model: LocationRetrievalModel instance
        continuous_features: Continuous input features (batch_size, n_continuous)
        categorical_features: Categorical input features (batch_size, n_categorical)
        n_samples: Number of forward passes with dropout
        
    Returns:
        (mean_predictions, std_predictions)
        Both have shape (batch_size, 4)
    """
    # Ensure model is in training mode (dropout enabled)
    model.train()
    
    predictions_list = []
    
    for _ in range(n_samples):
        # Forward pass with dropout
        pred = model(continuous_features, categorical_features)
        predictions_list.append(pred)
    
    # Stack predictions: (n_samples, batch_size, 4)
    predictions_stacked = mx.stack(predictions_list, axis=0)
    
    # Compute mean and std across samples
    mean_predictions = mx.mean(predictions_stacked, axis=0)
    std_predictions = mx.std(predictions_stacked, axis=0)
    
    return mean_predictions, std_predictions


def mc_dropout_predict_single(
    model,
    continuous_features: mx.array,
    categorical_features: mx.array,
    n_samples: int = 32
) -> Tuple[mx.array, mx.array]:
    """
    Make MC Dropout predictions for a single example.
    
    Args:
        model: LocationRetrievalModel instance
        continuous_features: Single example features (n_continuous,)
        categorical_features: Single example features (n_categorical,)
        n_samples: Number of forward passes
        
    Returns:
        (mean_prediction, std_prediction)
        Both have shape (4,)
    """
    # Add batch dimension
    continuous_batch = mx.expand_dims(continuous_features, axis=0)
    categorical_batch = mx.expand_dims(categorical_features, axis=0)
    
    # Get predictions
    mean_pred, std_pred = mc_dropout_predict(
        model,
        continuous_batch,
        categorical_batch,
        n_samples
    )
    
    # Remove batch dimension
    return mean_pred[0], std_pred[0]


def compute_uncertainty_metrics(
    predictions: mx.array,
    std_predictions: mx.array
) -> dict:
    """
    Compute uncertainty-related metrics.
    
    Args:
        predictions: Mean predictions (batch_size, 4)
        std_predictions: Standard deviation predictions (batch_size, 4)
        
    Returns:
        Dictionary with uncertainty metrics
    """
    # Average uncertainty across all dimensions
    mean_uncertainty = float(mx.mean(std_predictions))
    
    # Uncertainty per dimension
    lat_min_std = float(mx.mean(std_predictions[:, 0]))
    lng_min_std = float(mx.mean(std_predictions[:, 1]))
    lat_max_std = float(mx.mean(std_predictions[:, 2]))
    lng_max_std = float(mx.mean(std_predictions[:, 3]))
    
    # Coefficient of variation (std / mean) for area estimation
    # First compute predicted areas
    lat_diff = predictions[:, 2] - predictions[:, 0]
    lng_diff = predictions[:, 3] - predictions[:, 1]
    areas = mx.abs(lat_diff) * mx.abs(lng_diff)
    mean_area = float(mx.mean(areas))
    
    # Area uncertainty (propagated from coordinate uncertainties)
    # Simplified: sum of relative uncertainties
    lat_rel_uncertainty = mx.mean(std_predictions[:, 2] + std_predictions[:, 0])
    lng_rel_uncertainty = mx.mean(std_predictions[:, 3] + std_predictions[:, 1])
    area_uncertainty_estimate = float(lat_rel_uncertainty * lng_rel_uncertainty)
    
    return {
        'mean_uncertainty': mean_uncertainty,
        'lat_min_std': lat_min_std,
        'lng_min_std': lng_min_std,
        'lat_max_std': lat_max_std,
        'lng_max_std': lng_max_std,
        'mean_area': mean_area,
        'area_uncertainty': area_uncertainty_estimate,
    }


def calibration_analysis(
    predictions_mean: mx.array,
    predictions_std: mx.array,
    targets: mx.array,
    n_bins: int = 10
) -> dict:
    """
    Analyze calibration of uncertainty estimates.
    
    Good uncertainty estimates should have:
    - 68% of targets within 1 std of mean
    - 95% of targets within 2 std of mean
    
    Args:
        predictions_mean: Mean predictions (batch_size, 4)
        predictions_std: Std predictions (batch_size, 4)
        targets: True targets (batch_size, 4)
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary with calibration metrics
    """
    # Compute z-scores (how many std devs away from mean)
    z_scores = mx.abs((targets - predictions_mean) / (predictions_std + 1e-8))
    
    # Flatten to analyze all coordinates together
    z_scores_flat = z_scores.flatten()
    
    # Compute coverage at different confidence levels
    within_1std = float(mx.mean((z_scores_flat <= 1.0).astype(mx.float32)))
    within_2std = float(mx.mean((z_scores_flat <= 2.0).astype(mx.float32)))
    within_3std = float(mx.mean((z_scores_flat <= 3.0).astype(mx.float32)))
    
    return {
        'within_1std': within_1std,  # Should be ~0.68
        'within_2std': within_2std,  # Should be ~0.95
        'within_3std': within_3std,  # Should be ~0.997
        'mean_z_score': float(mx.mean(z_scores_flat)),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add src to path
    src_path = Path(__file__).parents[1]
    sys.path.insert(0, str(src_path))
    
    from models.location_model import LocationRetrievalModel
    
    print("Testing Monte Carlo Dropout...")
    
    # Create model
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        dropout_rate=0.5
    )
    
    # Create dummy input
    batch_size = 16
    continuous_features = mx.array(np.random.randn(batch_size, 9).astype(np.float32))
    categorical_features = mx.array(np.random.randn(batch_size, 19).astype(np.float32))
    
    # Standard prediction (dropout disabled)
    print("\n1. Standard prediction (dropout disabled):")
    model.eval()
    pred_standard = model(continuous_features, categorical_features)
    print(f"   Shape: {pred_standard.shape}")
    print(f"   Sample: {pred_standard[0]}")
    
    # MC Dropout prediction
    print("\n2. MC Dropout prediction (32 samples):")
    mean_pred, std_pred = mc_dropout_predict(
        model,
        continuous_features,
        categorical_features,
        n_samples=32
    )
    print(f"   Mean shape: {mean_pred.shape}")
    print(f"   Std shape: {std_pred.shape}")
    print(f"   Mean sample: {mean_pred[0]}")
    print(f"   Std sample: {std_pred[0]}")
    
    # Uncertainty metrics
    print("\n3. Uncertainty metrics:")
    metrics = compute_uncertainty_metrics(mean_pred, std_pred)
    for key, value in metrics.items():
        print(f"   {key}: {value:.6f}")
    
    # Test single example
    print("\n4. Single example MC Dropout:")
    single_cont = continuous_features[0]
    single_cat = categorical_features[0]
    mean_single, std_single = mc_dropout_predict_single(
        model, single_cont, single_cat, n_samples=32
    )
    print(f"   Mean: {mean_single}")
    print(f"   Std: {std_single}")
    
    # Test calibration analysis (with dummy targets)
    print("\n5. Calibration analysis:")
    targets = mean_pred + mx.random.normal(mean_pred.shape) * std_pred
    calibration = calibration_analysis(mean_pred, std_pred, targets)
    for key, value in calibration.items():
        print(f"   {key}: {value:.4f}")
    
    print("\n✓ MC Dropout tests passed!")

