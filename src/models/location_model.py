"""
Location Retrieval Model using MLX.
"""
import mlx.core as mx
import mlx.nn as nn
from typing import Dict, Tuple


class LocationRetrievalModel(nn.Module):
    """
    Neural network model for predicting relevant map areas.
    
    Architecture:
        - Embedding layer for categorical features
        - 2 hidden layers (256 units each) with ReLU and Dropout
        - Output: 4 floats (lat/lng offsets for rectangular area)
    """
    
    def __init__(
        self,
        n_continuous: int = 9,
        n_categorical: int = 19,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        dropout_rate: float = 0.5
    ):
        """
        Initialize the model.
        
        Args:
            n_continuous: Number of continuous features
            n_categorical: Number of categorical features
            embedding_dim: Dimension for categorical embeddings
            hidden_dim: Hidden layer dimension
            dropout_rate: Dropout probability
        """
        super().__init__()
        
        self.n_continuous = n_continuous
        self.n_categorical = n_categorical
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        
        # Embedding for categorical features
        # Simple approach: embed each categorical feature independently
        self.cat_embedding = nn.Linear(n_categorical, embedding_dim)
        
        # Calculate input dimension after concatenation
        input_dim = n_continuous + embedding_dim
        
        # Hidden layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        
        # Output layer: 4 values for bounding box
        # [lat_offset_min, lng_offset_min, lat_offset_max, lng_offset_max]
        self.output = nn.Linear(hidden_dim, 4)
    
    def __call__(self, continuous_features: mx.array, categorical_features: mx.array) -> mx.array:
        """
        Forward pass.
        
        Args:
            continuous_features: Shape (batch_size, n_continuous)
            categorical_features: Shape (batch_size, n_categorical)
            
        Returns:
            Predicted bounding box offsets, shape (batch_size, 4)
        """
        # Embed categorical features
        cat_embedded = self.cat_embedding(categorical_features)
        
        # Concatenate continuous and embedded categorical features
        x = mx.concatenate([continuous_features, cat_embedded], axis=1)
        
        # First hidden layer
        x = self.fc1(x)
        x = nn.relu(x)
        x = self.dropout1(x)
        
        # Second hidden layer
        x = self.fc2(x)
        x = nn.relu(x)
        x = self.dropout2(x)
        
        # Output layer
        output = self.output(x)
        
        return output
    
    def predict_with_dropout_disabled(
        self,
        continuous_features: mx.array,
        categorical_features: mx.array
    ) -> mx.array:
        """
        Prediction with dropout disabled (standard inference).
        
        Args:
            continuous_features: Shape (batch_size, n_continuous)
            categorical_features: Shape (batch_size, n_categorical)
            
        Returns:
            Predicted bounding box offsets, shape (batch_size, 4)
        """
        # Set model to eval mode to disable dropout
        self.eval()
        predictions = self(continuous_features, categorical_features)
        self.train()  # Reset to train mode
        return predictions
    
    def get_bounding_box(
        self,
        predictions: mx.array,
        search_center_lat: float,
        search_center_lng: float
    ) -> Tuple[float, float, float, float]:
        """
        Convert model predictions to actual bounding box coordinates.
        
        Args:
            predictions: Model output (4 values)
            search_center_lat: Search center latitude
            search_center_lng: Search center longitude
            
        Returns:
            (lat_min, lng_min, lat_max, lng_max)
        """
        # Predictions are offsets from search center
        pred = predictions.tolist() if hasattr(predictions, 'tolist') else predictions
        
        lat_min = search_center_lat + pred[0]
        lng_min = search_center_lng + pred[1]
        lat_max = search_center_lat + pred[2]
        lng_max = search_center_lng + pred[3]
        
        # Ensure min < max
        if lat_min > lat_max:
            lat_min, lat_max = lat_max, lat_min
        if lng_min > lng_max:
            lng_min, lng_max = lng_max, lng_min
        
        return lat_min, lng_min, lat_max, lng_max


def prepare_model_inputs(
    df,
    continuous_cols: list,
    categorical_cols: list
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Prepare inputs for the model from dataframe.
    
    Args:
        df: DataFrame with features
        continuous_cols: List of continuous feature column names
        categorical_cols: List of categorical feature column names
        
    Returns:
        (continuous_features, categorical_features, targets)
    """
    import numpy as np
    
    # Extract continuous features
    continuous_data = df[continuous_cols].values.astype(np.float32)
    continuous_features = mx.array(continuous_data)
    
    # Extract categorical features
    categorical_data = df[categorical_cols].values.astype(np.float32)
    categorical_features = mx.array(categorical_data)
    
    # Extract targets (if available)
    if 'target_latitude' in df.columns and 'target_longitude' in df.columns:
        # Compute offsets from search center
        target_lat_offset = df['target_latitude'] - df['search_latitude']
        target_lng_offset = df['target_longitude'] - df['search_longitude']
        
        # Create 4-value target: use small box around target
        # This represents "the listing must be within this area"
        # We'll use a small fixed-size box for simplicity
        epsilon = 0.01  # Small offset
        targets = np.stack([
            (target_lat_offset - epsilon).values,
            (target_lng_offset - epsilon).values,
            (target_lat_offset + epsilon).values,
            (target_lng_offset + epsilon).values,
        ], axis=1).astype(np.float32)
        
        targets = mx.array(targets)
    else:
        targets = None
    
    return continuous_features, categorical_features, targets


if __name__ == "__main__":
    # Test the model
    import numpy as np
    
    print("Testing LocationRetrievalModel...")
    
    # Create model
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        embedding_dim=64,
        hidden_dim=256,
        dropout_rate=0.5
    )
    
    # Create dummy input
    batch_size = 32
    continuous_features = mx.array(np.random.randn(batch_size, 9).astype(np.float32))
    categorical_features = mx.array(np.random.randn(batch_size, 19).astype(np.float32))
    
    # Forward pass
    output = model(continuous_features, categorical_features)
    
    print(f"Input shapes: continuous={continuous_features.shape}, categorical={categorical_features.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output sample: {output[0]}")
    
    # Test bounding box conversion
    search_lat, search_lng = 48.1351, 11.5820  # Munich
    bbox = model.get_bounding_box(output[0], search_lat, search_lng)
    print(f"\nBounding box for Munich search: {bbox}")
    
    print("\n✓ Model test passed!")

