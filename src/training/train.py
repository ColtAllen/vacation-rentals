"""
Training pipeline for location retrieval model.
"""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import json
from tqdm import tqdm


def load_training_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/val/test datasets."""
    train_df = pd.read_parquet(data_dir / "munich_train.parquet")
    val_df = pd.read_parquet(data_dir / "munich_val.parquet")
    test_df = pd.read_parquet(data_dir / "munich_test.parquet")
    
    print(f"Loaded {len(train_df)} train, {len(val_df)} val, {len(test_df)} test samples")
    return train_df, val_df, test_df


def prepare_features(
    df: pd.DataFrame
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Prepare features and targets from dataframe.
    
    Args:
        df: DataFrame with search features and targets
        
    Returns:
        (continuous_features, categorical_features, targets)
    """
    # Continuous features
    continuous_cols = [
        'search_latitude', 'search_longitude',
        'num_guests', 'stay_length_days',
        'price_min', 'price_max',
        'season_cos', 'season_sin',
        'location_type_encoded'
    ]
    
    continuous_data = df[continuous_cols].values.astype(np.float32)
    continuous_features = mx.array(continuous_data)
    
    # For now, use simplified categorical features (will enhance in feature engineering)
    # Create dummy categorical features
    batch_size = len(df)
    categorical_features = mx.zeros((batch_size, 19))
    
    # Targets: compute offsets from search center to target
    target_lat_offset = (df['target_latitude'] - df['search_latitude']).values
    target_lng_offset = (df['target_longitude'] - df['search_longitude']).values
    
    # Create bounding box targets (small box around target listing)
    epsilon = 0.005  # ~500m box
    targets = np.stack([
        target_lat_offset - epsilon,
        target_lng_offset - epsilon,
        target_lat_offset + epsilon,
        target_lng_offset + epsilon,
    ], axis=1).astype(np.float32)
    
    targets_mx = mx.array(targets)
    
    return continuous_features, categorical_features, targets_mx


def create_batches(
    continuous: mx.array,
    categorical: mx.array,
    targets: mx.array,
    batch_size: int,
    shuffle: bool = True
) -> List[Tuple[mx.array, mx.array, mx.array]]:
    """
    Create batches from data.
    
    Args:
        continuous: Continuous features
        categorical: Categorical features
        targets: Target values
        batch_size: Batch size
        shuffle: Whether to shuffle data
        
    Returns:
        List of (continuous_batch, categorical_batch, targets_batch) tuples
    """
    n_samples = continuous.shape[0]
    indices = np.arange(n_samples)
    
    if shuffle:
        np.random.shuffle(indices)
    
    batches = []
    for i in range(0, n_samples, batch_size):
        batch_indices = indices[i:i + batch_size]
        
        cont_batch = continuous[batch_indices]
        cat_batch = categorical[batch_indices]
        target_batch = targets[batch_indices]
        
        batches.append((cont_batch, cat_batch, target_batch))
    
    return batches


def train_epoch(
    model,
    optimizer,
    batches: List[Tuple[mx.array, mx.array, mx.array]],
    loss_fn
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: LocationRetrievalModel
        optimizer: MLX optimizer
        batches: List of batches
        loss_fn: Loss function
        
    Returns:
        Dictionary with epoch metrics
    """
    model.train()
    
    total_loss = 0.0
    n_batches = 0
    
    for cont_batch, cat_batch, target_batch in batches:
        # Define loss function for this batch
        def batch_loss_fn(model):
            predictions = model(cont_batch, cat_batch)
            return loss_fn(predictions, target_batch)
        
        # Compute loss and gradients
        loss, grads = mx.value_and_grad(batch_loss_fn)(model)
        
        # Update parameters
        optimizer.update(model, grads)
        
        # Evaluate updated parameters
        mx.eval(model.parameters(), optimizer.state)
        
        total_loss += float(loss)
        n_batches += 1
    
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    
    return {'loss': avg_loss}


def evaluate(
    model,
    batches: List[Tuple[mx.array, mx.array, mx.array]],
    loss_fn
) -> Dict[str, float]:
    """
    Evaluate model on validation/test set.
    
    Args:
        model: LocationRetrievalModel
        batches: List of batches
        loss_fn: Loss function
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    total_loss = 0.0
    n_batches = 0
    
    for cont_batch, cat_batch, target_batch in batches:
        predictions = model(cont_batch, cat_batch)
        loss = loss_fn(predictions, target_batch)
        
        total_loss += float(loss)
        n_batches += 1
    
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    
    return {'loss': avg_loss}


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change in loss to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.should_stop


def train_model(
    model,
    train_data: Tuple[mx.array, mx.array, mx.array],
    val_data: Tuple[mx.array, mx.array, mx.array],
    loss_fn,
    n_epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 1e-4,
    patience: int = 10,
    save_path: Path = None
) -> Dict[str, List[float]]:
    """
    Train the model with early stopping.
    
    Args:
        model: LocationRetrievalModel
        train_data: (continuous, categorical, targets) for training
        val_data: (continuous, categorical, targets) for validation
        loss_fn: Loss function
        n_epochs: Maximum number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        patience: Early stopping patience
        save_path: Path to save best model
        
    Returns:
        Dictionary with training history
    """
    print("Starting training...")
    print(f"Epochs: {n_epochs}, Batch size: {batch_size}, LR: {learning_rate}")
    
    # Initialize optimizer
    optimizer = optim.Adam(learning_rate=learning_rate)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=patience)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
    }
    
    # Prepare data
    train_cont, train_cat, train_targets = train_data
    val_cont, val_cat, val_targets = val_data
    
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(n_epochs):
        # Create batches
        train_batches = create_batches(
            train_cont, train_cat, train_targets,
            batch_size, shuffle=True
        )
        
        val_batches = create_batches(
            val_cont, val_cat, val_targets,
            batch_size, shuffle=False
        )
        
        # Train
        train_metrics = train_epoch(model, optimizer, train_batches, loss_fn)
        
        # Validate
        val_metrics = evaluate(model, val_batches, loss_fn)
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        
        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{n_epochs}: "
                  f"Train Loss: {train_metrics['loss']:.6f}, "
                  f"Val Loss: {val_metrics['loss']:.6f}")
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            if save_path:
                save_model(model, save_path)
        
        # Early stopping
        if early_stopping(val_metrics['loss']):
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    return history


def save_model(model, save_path: Path):
    """Save model weights."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model weights as numpy arrays
    weights = {}
    for name, param in model.parameters().items():
        weights[name] = np.array(param)
    
    np.savez(save_path, **weights)
    print(f"Model saved to {save_path}")


def load_model(model, load_path: Path):
    """Load model weights."""
    weights = np.load(load_path)
    
    # Update model parameters
    model_params = model.parameters()
    for name in weights.files:
        if name in model_params:
            model_params[name] = mx.array(weights[name])
    
    model.update(model_params)
    print(f"Model loaded from {load_path}")


if __name__ == "__main__":
    import sys
    
    # Add src to path
    src_path = Path(__file__).parents[1]
    sys.path.insert(0, str(src_path))
    
    from models.location_model import LocationRetrievalModel
    from models.loss_functions import location_retrieval_loss
    
    print("=" * 60)
    print("Training Location Retrieval Model")
    print("=" * 60)
    
    # Load data
    data_dir = Path(__file__).parents[2] / "data" / "processed"
    train_df, val_df, test_df = load_training_data(data_dir)
    
    # Prepare features
    print("\nPreparing features...")
    train_data = prepare_features(train_df)
    val_data = prepare_features(val_df)
    test_data = prepare_features(test_df)
    
    # Create model
    print("\nInitializing model...")
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        hidden_dim=256,
        dropout_rate=0.5
    )
    
    # Train
    print("\nTraining...")
    save_path = Path(__file__).parents[2] / "models" / "location_retrieval_model.npz"
    
    history = train_model(
        model,
        train_data,
        val_data,
        loss_fn=location_retrieval_loss,
        n_epochs=50,
        batch_size=256,
        learning_rate=1e-4,
        patience=10,
        save_path=save_path
    )
    
    # Test
    print("\nEvaluating on test set...")
    test_cont, test_cat, test_targets = test_data
    test_batches = create_batches(test_cont, test_cat, test_targets, 256, shuffle=False)
    test_metrics = evaluate(model, test_batches, location_retrieval_loss)
    print(f"Test Loss: {test_metrics['loss']:.6f}")
    
    # Save history
    history_path = Path(__file__).parents[2] / "models" / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

