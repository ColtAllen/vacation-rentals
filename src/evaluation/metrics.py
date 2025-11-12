"""
Evaluation metrics for location retrieval model.
"""
import mlx.core as mx
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List


def point_in_box(
    point_lat: float,
    point_lng: float,
    box_lat_min: float,
    box_lng_min: float,
    box_lat_max: float,
    box_lng_max: float
) -> bool:
    """
    Check if a point is inside a bounding box.
    
    Args:
        point_lat: Point latitude
        point_lng: Point longitude
        box_lat_min: Box minimum latitude
        box_lng_min: Box minimum longitude
        box_lat_max: Box maximum latitude
        box_lng_max: Box maximum longitude
        
    Returns:
        True if point is inside box
    """
    return (box_lat_min <= point_lat <= box_lat_max and
            box_lng_min <= point_lng <= box_lng_max)


def compute_booking_recall(
    predictions: mx.array,
    targets: mx.array,
    search_centers: np.ndarray
) -> float:
    """
    Compute booking recall: % of booked listings contained in predicted areas.
    
    Args:
        predictions: Predicted bounding box offsets (batch_size, 4)
        targets: Target offsets (batch_size, 4) 
        search_centers: Search center coordinates (batch_size, 2) [lat, lng]
        
    Returns:
        Recall percentage (0-1)
    """
    pred_np = np.array(predictions)
    target_np = np.array(targets)
    
    n_samples = len(pred_np)
    contained = 0
    
    for i in range(n_samples):
        # Convert offsets to absolute coordinates
        search_lat, search_lng = search_centers[i]
        
        # Predicted box
        pred_lat_min = search_lat + pred_np[i, 0]
        pred_lng_min = search_lng + pred_np[i, 1]
        pred_lat_max = search_lat + pred_np[i, 2]
        pred_lng_max = search_lng + pred_np[i, 3]
        
        # Ensure min < max
        if pred_lat_min > pred_lat_max:
            pred_lat_min, pred_lat_max = pred_lat_max, pred_lat_min
        if pred_lng_min > pred_lng_max:
            pred_lng_min, pred_lng_max = pred_lng_max, pred_lng_min
        
        # Target point (center of target box)
        target_lat = search_lat + (target_np[i, 0] + target_np[i, 2]) / 2
        target_lng = search_lng + (target_np[i, 1] + target_np[i, 3]) / 2
        
        # Check containment
        if point_in_box(target_lat, target_lng,
                       pred_lat_min, pred_lng_min,
                       pred_lat_max, pred_lng_max):
            contained += 1
    
    recall = contained / n_samples if n_samples > 0 else 0.0
    return recall


def compute_area_efficiency(
    predictions: mx.array
) -> Dict[str, float]:
    """
    Compute area efficiency metrics.
    
    Args:
        predictions: Predicted bounding box offsets (batch_size, 4)
        
    Returns:
        Dictionary with area metrics
    """
    pred_np = np.array(predictions)
    
    # Compute areas (in degree-squared, approximate)
    lat_diff = np.abs(pred_np[:, 2] - pred_np[:, 0])
    lng_diff = np.abs(pred_np[:, 3] - pred_np[:, 1])
    areas = lat_diff * lng_diff
    
    # Convert to approximate km^2
    # 1 degree lat ≈ 111 km, 1 degree lng ≈ 111 * cos(lat) km
    # Assuming Munich latitude ~48 degrees
    lat_km = lat_diff * 111.0
    lng_km = lng_diff * 111.0 * np.cos(np.radians(48))
    areas_km2 = lat_km * lng_km
    
    return {
        'mean_area_deg2': float(np.mean(areas)),
        'median_area_deg2': float(np.median(areas)),
        'std_area_deg2': float(np.std(areas)),
        'mean_area_km2': float(np.mean(areas_km2)),
        'median_area_km2': float(np.median(areas_km2)),
        'min_area_km2': float(np.min(areas_km2)),
        'max_area_km2': float(np.max(areas_km2)),
    }


def compute_uncertainty_calibration(
    predictions_mean: mx.array,
    predictions_std: mx.array,
    targets: mx.array
) -> Dict[str, float]:
    """
    Compute uncertainty calibration metrics.
    
    Good calibration means:
    - 68% of targets within 1 std
    - 95% of targets within 2 std
    
    Args:
        predictions_mean: Mean predictions (batch_size, 4)
        predictions_std: Std predictions (batch_size, 4)
        targets: True targets (batch_size, 4)
        
    Returns:
        Dictionary with calibration metrics
    """
    mean_np = np.array(predictions_mean)
    std_np = np.array(predictions_std)
    target_np = np.array(targets)
    
    # Compute z-scores
    z_scores = np.abs((target_np - mean_np) / (std_np + 1e-8))
    
    # Flatten to analyze all coordinates
    z_flat = z_scores.flatten()
    
    # Coverage at different confidence levels
    within_1std = np.mean(z_flat <= 1.0)
    within_2std = np.mean(z_flat <= 2.0)
    within_3std = np.mean(z_flat <= 3.0)
    
    # Mean absolute error
    mae = np.mean(np.abs(target_np - mean_np))
    
    # RMSE
    rmse = np.sqrt(np.mean((target_np - mean_np) ** 2))
    
    return {
        'within_1std': float(within_1std),  # Should be ~0.68
        'within_2std': float(within_2std),  # Should be ~0.95
        'within_3std': float(within_3std),  # Should be ~0.997
        'mean_z_score': float(np.mean(z_flat)),
        'mae': float(mae),
        'rmse': float(rmse),
    }


def compute_exploration_analysis(
    predictions_mean: mx.array,
    predictions_ucb: mx.array,
    predictions_std: mx.array
) -> Dict[str, float]:
    """
    Analyze exploration behavior: how much do UCB predictions expand areas?
    
    Args:
        predictions_mean: Mean predictions (batch_size, 4)
        predictions_ucb: UCB predictions (batch_size, 4)
        predictions_std: Std predictions (batch_size, 4)
        
    Returns:
        Dictionary with exploration metrics
    """
    mean_np = np.array(predictions_mean)
    ucb_np = np.array(predictions_ucb)
    std_np = np.array(predictions_std)
    
    # Compute mean areas
    mean_lat_diff = np.abs(mean_np[:, 2] - mean_np[:, 0])
    mean_lng_diff = np.abs(mean_np[:, 3] - mean_np[:, 1])
    mean_areas = mean_lat_diff * mean_lng_diff
    
    # Compute UCB areas
    ucb_lat_diff = np.abs(ucb_np[:, 2] - ucb_np[:, 0])
    ucb_lng_diff = np.abs(ucb_np[:, 3] - ucb_np[:, 1])
    ucb_areas = ucb_lat_diff * ucb_lng_diff
    
    # Expansion ratios
    expansion_ratios = ucb_areas / (mean_areas + 1e-8)
    
    # Mean uncertainty
    mean_uncertainty = np.mean(std_np)
    
    return {
        'mean_expansion_ratio': float(np.mean(expansion_ratios)),
        'median_expansion_ratio': float(np.median(expansion_ratios)),
        'min_expansion_ratio': float(np.min(expansion_ratios)),
        'max_expansion_ratio': float(np.max(expansion_ratios)),
        'mean_uncertainty': float(mean_uncertainty),
    }


def evaluate_model_comprehensive(
    model,
    test_data: Tuple[mx.array, mx.array, mx.array],
    search_centers: np.ndarray,
    n_mc_samples: int = 32,
    exploration_factor: float = 2.0
) -> Dict[str, Dict]:
    """
    Comprehensive model evaluation with all metrics.
    
    Args:
        model: Trained LocationRetrievalModel
        test_data: (continuous, categorical, targets) for test set
        search_centers: Search center coordinates (n_samples, 2)
        n_mc_samples: Number of MC Dropout samples
        exploration_factor: UCB exploration factor
        
    Returns:
        Dictionary with all evaluation metrics
    """
    from models.mc_dropout import mc_dropout_predict
    from models.ucb_exploration import compute_ucb_area
    
    continuous, categorical, targets = test_data
    
    print("Running comprehensive evaluation...")
    
    # 1. Standard predictions (dropout disabled)
    print("  1. Computing standard predictions...")
    model.eval()
    predictions_standard = model(continuous, categorical)
    
    # 2. MC Dropout predictions
    print(f"  2. Computing MC Dropout predictions ({n_mc_samples} samples)...")
    predictions_mean, predictions_std = mc_dropout_predict(
        model, continuous, categorical, n_mc_samples
    )
    
    # 3. UCB predictions
    print(f"  3. Computing UCB predictions (k={exploration_factor})...")
    predictions_ucb = compute_ucb_area(
        predictions_mean, predictions_std, exploration_factor
    )
    
    # Compute metrics for each prediction type
    results = {}
    
    # Standard predictions
    print("  4. Computing metrics for standard predictions...")
    results['standard'] = {
        'recall': compute_booking_recall(predictions_standard, targets, search_centers),
        'area': compute_area_efficiency(predictions_standard),
    }
    
    # Mean predictions
    print("  5. Computing metrics for mean predictions...")
    results['mean'] = {
        'recall': compute_booking_recall(predictions_mean, targets, search_centers),
        'area': compute_area_efficiency(predictions_mean),
        'calibration': compute_uncertainty_calibration(
            predictions_mean, predictions_std, targets
        ),
    }
    
    # UCB predictions
    print("  6. Computing metrics for UCB predictions...")
    results['ucb'] = {
        'recall': compute_booking_recall(predictions_ucb, targets, search_centers),
        'area': compute_area_efficiency(predictions_ucb),
        'exploration': compute_exploration_analysis(
            predictions_mean, predictions_ucb, predictions_std
        ),
    }
    
    print("Evaluation complete!")
    return results


def print_evaluation_report(results: Dict[str, Dict]):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    
    for pred_type, metrics in results.items():
        print(f"\n{pred_type.upper()} PREDICTIONS:")
        print("-" * 40)
        
        if 'recall' in metrics:
            print(f"  Booking Recall: {metrics['recall']:.2%}")
        
        if 'area' in metrics:
            print(f"  Mean Area: {metrics['area']['mean_area_km2']:.2f} km²")
            print(f"  Median Area: {metrics['area']['median_area_km2']:.2f} km²")
        
        if 'calibration' in metrics:
            cal = metrics['calibration']
            print(f"  Within 1σ: {cal['within_1std']:.2%} (target: 68%)")
            print(f"  Within 2σ: {cal['within_2std']:.2%} (target: 95%)")
            print(f"  MAE: {cal['mae']:.6f}")
        
        if 'exploration' in metrics:
            exp = metrics['exploration']
            print(f"  Mean Expansion: {exp['mean_expansion_ratio']:.2f}x")
            print(f"  Mean Uncertainty: {exp['mean_uncertainty']:.6f}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add src to path
    src_path = Path(__file__).parents[1]
    sys.path.insert(0, str(src_path))
    
    from models.location_model import LocationRetrievalModel
    from training.train import load_training_data, prepare_features
    
    print("=" * 60)
    print("Evaluating Location Retrieval Model")
    print("=" * 60)
    
    # Load test data
    data_dir = Path(__file__).parents[2] / "data" / "processed"
    _, _, test_df = load_training_data(data_dir)
    
    # Prepare features
    test_data = prepare_features(test_df)
    
    # Extract search centers
    search_centers = test_df[['search_latitude', 'search_longitude']].values
    
    # Load trained model (or use dummy for testing)
    model = LocationRetrievalModel(n_continuous=9, n_categorical=19)
    
    # Comprehensive evaluation
    results = evaluate_model_comprehensive(
        model,
        test_data,
        search_centers,
        n_mc_samples=32,
        exploration_factor=2.0
    )
    
    # Print report
    print_evaluation_report(results)
    
    # Save results
    import json
    results_path = Path(__file__).parents[2] / "models" / "evaluation_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON
    def convert_to_json_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        else:
            return obj
    
    results_json = convert_to_json_serializable(results)
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\nResults saved to {results_path}")

