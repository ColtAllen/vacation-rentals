"""
Location Retrieval Model using PyTorch Lightning.

Neural network for predicting relevant map areas for vacation rental searches.
"""
from typing import Any, Dict, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau


class LocationRetrievalModel(pl.LightningModule):
    """
    PyTorch Lightning model for predicting relevant map areas.

    Architecture:
        - Embedding layer for categorical features
        - 2 hidden layers (256 units each) with ReLU and Dropout
        - Output: 4 floats (lat/lng offsets for rectangular area)

    Loss Function:
        Custom loss combining:
        - Containment loss: Ensures booking location is within predicted box
        - Area penalty: Encourages smaller, focused boxes
        - Validity loss: Ensures min < max for coordinates
    """

    def __init__(
        self,
        n_continuous: int = 9,
        n_categorical: int = 19,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        dropout_rate: float = 0.5,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        loss_weights: Dict[str, float] = None,
    ):
        """
        Initialize the model.

        Args:
            n_continuous: Number of continuous features
            n_categorical: Number of categorical features
            embedding_dim: Dimension for categorical embeddings
            hidden_dim: Hidden layer dimension
            dropout_rate: Dropout probability
            learning_rate: Learning rate for Adam optimizer
            weight_decay: L2 regularization strength
            loss_weights: Weights for loss components
                {containment: 10.0, area: 1.0, validity: 5.0}
        """
        super().__init__()
        self.save_hyperparameters()

        self.n_continuous = n_continuous
        self.n_categorical = n_categorical
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Default loss weights
        self.loss_weights = loss_weights or {
            "containment": 10.0,
            "area": 1.0,
            "validity": 5.0,
        }

        # Embedding for categorical features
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

    def forward(
        self, continuous_features: torch.Tensor, categorical_features: torch.Tensor
    ) -> torch.Tensor:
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
        x = torch.cat([continuous_features, cat_embedded], dim=1)

        # First hidden layer
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        # Second hidden layer
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        # Output layer
        output = self.output(x)

        return output

    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        search_coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute custom loss function.

        Args:
            predictions: Model predictions (batch_size, 4)
                [lat_offset_min, lng_offset_min, lat_offset_max, lng_offset_max]
            targets: Target bounding boxes (batch_size, 4)
                Same format as predictions
            search_coords: Search center coordinates (batch_size, 2)
                [search_lat, search_lng]

        Returns:
            total_loss: Combined loss value
            loss_components: Dict with individual loss components
        """
        # 1. Containment Loss
        # Penalize if target box is not fully contained in predicted box
        pred_lat_min = search_coords[:, 0] + predictions[:, 0]
        pred_lng_min = search_coords[:, 1] + predictions[:, 1]
        pred_lat_max = search_coords[:, 0] + predictions[:, 2]
        pred_lng_max = search_coords[:, 1] + predictions[:, 3]

        target_lat_min = search_coords[:, 0] + targets[:, 0]
        target_lng_min = search_coords[:, 1] + targets[:, 1]
        target_lat_max = search_coords[:, 0] + targets[:, 2]
        target_lng_max = search_coords[:, 1] + targets[:, 3]

        # Compute containment violations
        lat_min_violation = F.relu(target_lat_min - pred_lat_min)
        lng_min_violation = F.relu(target_lng_min - pred_lng_min)
        lat_max_violation = F.relu(pred_lat_max - target_lat_max)
        lng_max_violation = F.relu(pred_lng_max - target_lng_max)

        containment_loss = (
            lat_min_violation + lng_min_violation + lat_max_violation + lng_max_violation
        ).mean()

        # 2. Area Penalty
        # Encourage smaller boxes to avoid over-prediction
        pred_width = pred_lat_max - pred_lat_min
        pred_height = pred_lng_max - pred_lng_min
        pred_area = pred_width * pred_height
        area_penalty = pred_area.mean()

        # 3. Validity Loss
        # Ensure min < max
        lat_validity = F.relu(pred_lat_min - pred_lat_max)
        lng_validity = F.relu(pred_lng_min - pred_lng_max)
        validity_loss = (lat_validity + lng_validity).mean()

        # Combine losses
        total_loss = (
            self.loss_weights["containment"] * containment_loss
            + self.loss_weights["area"] * area_penalty
            + self.loss_weights["validity"] * validity_loss
        )

        loss_components = {
            "loss": total_loss,
            "containment_loss": containment_loss,
            "area_penalty": area_penalty,
            "validity_loss": validity_loss,
        }

        return total_loss, loss_components

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        continuous = batch["continuous"]
        categorical = batch["categorical"]
        targets = batch["targets"]
        search_coords = batch["search_coords"]

        # Forward pass
        predictions = self(continuous, categorical)

        # Compute loss
        loss, components = self.compute_loss(predictions, targets, search_coords)

        # Log metrics
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/containment_loss", components["containment_loss"])
        self.log("train/area_penalty", components["area_penalty"])
        self.log("train/validity_loss", components["validity_loss"])

        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        """Validation step."""
        continuous = batch["continuous"]
        categorical = batch["categorical"]
        targets = batch["targets"]
        search_coords = batch["search_coords"]

        # Forward pass
        predictions = self(continuous, categorical)

        # Compute loss
        loss, components = self.compute_loss(predictions, targets, search_coords)

        # Log metrics
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/containment_loss", components["containment_loss"])
        self.log("val/area_penalty", components["area_penalty"])
        self.log("val/validity_loss", components["validity_loss"])

        return loss

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        """Test step."""
        continuous = batch["continuous"]
        categorical = batch["categorical"]
        targets = batch["targets"]
        search_coords = batch["search_coords"]

        # Forward pass
        predictions = self(continuous, categorical)

        # Compute loss
        loss, components = self.compute_loss(predictions, targets, search_coords)

        # Log metrics
        self.log("test/loss", loss)
        self.log("test/containment_loss", components["containment_loss"])
        self.log("test/area_penalty", components["area_penalty"])
        self.log("test/validity_loss", components["validity_loss"])

        return loss

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers."""
        optimizer = Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=True,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def predict_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """Prediction step."""
        continuous = batch["continuous"]
        categorical = batch["categorical"]
        return self(continuous, categorical)

    def get_bounding_box(
        self,
        predictions: torch.Tensor,
        search_center_lat: float,
        search_center_lng: float,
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
        if predictions.dim() > 1:
            predictions = predictions[0]

        pred = predictions.detach().cpu().numpy()

        lat_min = search_center_lat + pred[0]
        lng_min = search_center_lng + pred[1]
        lat_max = search_center_lat + pred[2]
        lng_max = search_center_lng + pred[3]

        # Ensure min < max
        if lat_min > lat_max:
            lat_min, lat_max = lat_max, lat_min
        if lng_min > lng_max:
            lng_min, lng_max = lng_max, lng_min

        return float(lat_min), float(lng_min), float(lat_max), float(lng_max)


if __name__ == "__main__":
    """Test the model."""
    print("Testing LocationRetrievalModel (PyTorch Lightning)...")

    # Create model
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        embedding_dim=64,
        hidden_dim=256,
        dropout_rate=0.5,
    )

    # Create dummy input
    batch_size = 32
    continuous_features = torch.randn(batch_size, 9)
    categorical_features = torch.randn(batch_size, 19)

    # Forward pass
    output = model(continuous_features, categorical_features)

    print(
        f"Input shapes: continuous={continuous_features.shape}, "
        f"categorical={categorical_features.shape}"
    )
    print(f"Output shape: {output.shape}")
    print(f"Output sample: {output[0]}")

    # Test bounding box conversion
    search_lat, search_lng = 48.1351, 11.5820  # Munich
    bbox = model.get_bounding_box(output[0], search_lat, search_lng)
    print(f"\nBounding box for Munich search: {bbox}")

    # Test loss computation
    targets = torch.randn(batch_size, 4)
    search_coords = torch.randn(batch_size, 2)
    loss, components = model.compute_loss(output, targets, search_coords)
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Components: {[(k, v.item()) for k, v in components.items()]}")

    print("\n✓ Model test passed!")
