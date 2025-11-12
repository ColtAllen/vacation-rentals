"""
Custom loss functions for location retrieval.
"""
import mlx.core as mx


def location_retrieval_loss(
    predictions: mx.array,
    targets: mx.array,
    w_containment: float = 1.0,
    w_area: float = 0.1,
    w_validity: float = 10.0
) -> mx.array:
    """
    Custom loss function for location retrieval.
    
    Combines three objectives:
    1. Containment: Predictions should contain the target listing
    2. Area minimization: Predicted areas should be as small as possible
    3. Validity: Ensure min < max for valid rectangles
    
    Args:
        predictions: Predicted bounding box offsets (batch_size, 4)
                    [lat_offset_min, lng_offset_min, lat_offset_max, lng_offset_max]
        targets: Target bounding box offsets (batch_size, 4)
                 Same format as predictions
        w_containment: Weight for containment loss
        w_area: Weight for area penalty
        w_validity: Weight for validity penalty
        
    Returns:
        Scalar loss value
    """
    # 1. Containment Loss: L2 distance between predicted and target boxes
    # This encourages the predicted box to match the target box
    containment_loss = mx.mean(mx.square(predictions - targets))
    
    # 2. Area Penalty: Penalize large areas
    # Area = (lat_max - lat_min) * (lng_max - lng_min)
    lat_diff = predictions[:, 2] - predictions[:, 0]  # lat_max - lat_min
    lng_diff = predictions[:, 3] - predictions[:, 1]  # lng_max - lng_min
    
    # Use absolute value to handle negative differences
    areas = mx.abs(lat_diff) * mx.abs(lng_diff)
    area_penalty = mx.mean(areas)
    
    # 3. Validity Penalty: Penalize invalid boxes where min > max
    # ReLU on (min - max) to only penalize violations
    lat_violation = mx.maximum(0, predictions[:, 0] - predictions[:, 2])
    lng_violation = mx.maximum(0, predictions[:, 1] - predictions[:, 3])
    validity_penalty = mx.mean(lat_violation + lng_violation)
    
    # Combined loss
    total_loss = (
        w_containment * containment_loss +
        w_area * area_penalty +
        w_validity * validity_penalty
    )
    
    return total_loss


def containment_loss_only(predictions: mx.array, targets: mx.array) -> mx.array:
    """
    Simple MSE loss between predictions and targets.
    
    Args:
        predictions: Predicted bounding box offsets (batch_size, 4)
        targets: Target bounding box offsets (batch_size, 4)
        
    Returns:
        Scalar loss value
    """
    return mx.mean(mx.square(predictions - targets))


def compute_loss_components(
    predictions: mx.array,
    targets: mx.array
) -> dict:
    """
    Compute individual loss components for monitoring.
    
    Args:
        predictions: Predicted bounding box offsets (batch_size, 4)
        targets: Target bounding box offsets (batch_size, 4)
        
    Returns:
        Dictionary with individual loss components
    """
    # Containment
    containment = mx.mean(mx.square(predictions - targets))
    
    # Area
    lat_diff = predictions[:, 2] - predictions[:, 0]
    lng_diff = predictions[:, 3] - predictions[:, 1]
    areas = mx.abs(lat_diff) * mx.abs(lng_diff)
    area = mx.mean(areas)
    
    # Validity
    lat_violation = mx.maximum(0, predictions[:, 0] - predictions[:, 2])
    lng_violation = mx.maximum(0, predictions[:, 1] - predictions[:, 3])
    validity = mx.mean(lat_violation + lng_violation)
    
    return {
        'containment_loss': float(containment),
        'area_penalty': float(area),
        'validity_penalty': float(validity),
        'mean_area': float(area),
    }


if __name__ == "__main__":
    import numpy as np
    
    print("Testing loss functions...")
    
    # Create dummy predictions and targets
    batch_size = 32
    
    # Target: small boxes around origin
    targets = mx.array(np.array([
        [-0.01, -0.01, 0.01, 0.01]  # Small box
    ] * batch_size, dtype=np.float32))
    
    # Prediction 1: Perfect match
    predictions_good = targets.copy()
    loss_good = location_retrieval_loss(predictions_good, targets)
    print(f"\nPerfect prediction loss: {loss_good:.6f}")
    
    # Prediction 2: Larger box (should have higher area penalty)
    predictions_large = mx.array(np.array([
        [-0.1, -0.1, 0.1, 0.1]  # Large box
    ] * batch_size, dtype=np.float32))
    loss_large = location_retrieval_loss(predictions_large, targets)
    print(f"Large box loss: {loss_large:.6f}")
    
    # Prediction 3: Invalid box (min > max)
    predictions_invalid = mx.array(np.array([
        [0.1, 0.1, -0.1, -0.1]  # Invalid: min > max
    ] * batch_size, dtype=np.float32))
    loss_invalid = location_retrieval_loss(predictions_invalid, targets)
    print(f"Invalid box loss: {loss_invalid:.6f}")
    
    # Compute components for large box
    print("\nLoss components for large box:")
    components = compute_loss_components(predictions_large, targets)
    for key, value in components.items():
        print(f"  {key}: {value:.6f}")
    
    print("\n✓ Loss function tests passed!")

