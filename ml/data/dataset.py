"""
PyTorch Dataset for location retrieval model.

Loads data from Parquet files exported by dbt.
"""
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class LocationRetrievalDataset(Dataset):
    """
    PyTorch Dataset for location retrieval training.

    Loads features from Parquet files exported by dbt.
    """

    def __init__(
        self,
        data_path: str,
        continuous_cols: list = None,
        categorical_cols: list = None,
        target_cols: list = None,
        transform: Optional[Callable] = None,
    ):
        """
        Initialize dataset.

        Args:
            data_path: Path to Parquet file
            continuous_cols: List of continuous feature columns
            categorical_cols: List of categorical feature columns
            target_cols: List of target columns
            transform: Optional transform to apply to features
        """
        self.data_path = Path(data_path)
        self.transform = transform

        # Load data
        self.df = pd.read_parquet(self.data_path)

        # Default columns if not specified
        if continuous_cols is None:
            continuous_cols = [
                "search_latitude",
                "search_longitude",
                "search_year",
                "search_month",
                "search_dayofweek",
                "is_weekend",
                "is_summer",
                "price_per_night",
                "neighborhood_listing_count",
                "neighborhood_avg_price",
                "neighborhood_median_price",
            ]

        if categorical_cols is None:
            # One-hot encoded categorical features
            categorical_cols = [
                col
                for col in self.df.columns
                if col.startswith("preferred_room_type_")
                or col.startswith("preferred_property_type_")
                or col.startswith("booked_neighborhood_")
            ]
            # If one-hot columns don't exist, use original columns
            if not categorical_cols:
                categorical_cols = [
                    "preferred_room_type",
                    "preferred_property_type",
                    "booked_neighborhood",
                ]

        if target_cols is None:
            target_cols = ["target_lat", "target_lon"]

        self.continuous_cols = continuous_cols
        self.categorical_cols = categorical_cols
        self.target_cols = target_cols

        # Validate columns exist
        for col in continuous_cols + categorical_cols + target_cols:
            if col not in self.df.columns:
                available = self.df.columns.tolist()
                print(f"Warning: Column '{col}' not found. Available: {available}")

        # Preprocess categorical columns if needed (simple label encoding)
        for col in categorical_cols:
            if col in self.df.columns and self.df[col].dtype == "object":
                self.df[col] = pd.Categorical(self.df[col]).codes

        # Fill NaN values
        self.df = self.df.fillna(0.0)

    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Dictionary with:
                - continuous: Continuous features
                - categorical: Categorical features
                - targets: Target bounding box offsets
                - search_coords: Search center coordinates
        """
        row = self.df.iloc[idx]

        # Extract features
        continuous = torch.tensor(
            row[self.continuous_cols].values.astype("float32"),
            dtype=torch.float32,
        )

        categorical = torch.tensor(
            row[self.categorical_cols].values.astype("float32"),
            dtype=torch.float32,
        )

        # Extract targets
        search_lat = row["search_latitude"]
        search_lon = row["search_longitude"]
        target_lat = row["target_lat"]
        target_lon = row["target_lon"]

        # Compute offsets from search center
        lat_offset = target_lat - search_lat
        lon_offset = target_lon - search_lon

        # Create small box around target (epsilon around the point)
        epsilon = 0.01
        targets = torch.tensor(
            [
                lat_offset - epsilon,
                lon_offset - epsilon,
                lat_offset + epsilon,
                lon_offset + epsilon,
            ],
            dtype=torch.float32,
        )

        # Search coordinates for loss computation
        search_coords = torch.tensor(
            [search_lat, search_lon],
            dtype=torch.float32,
        )

        sample = {
            "continuous": continuous,
            "categorical": categorical,
            "targets": targets,
            "search_coords": search_coords,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


def create_dataloaders(
    train_path: str,
    val_path: str,
    test_path: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    **dataset_kwargs,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create train, validation, and test dataloaders.

    Args:
        train_path: Path to training Parquet file
        val_path: Path to validation Parquet file
        test_path: Path to test Parquet file (optional)
        batch_size: Batch size
        num_workers: Number of worker processes
        **dataset_kwargs: Additional arguments for LocationRetrievalDataset

    Returns:
        (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = LocationRetrievalDataset(train_path, **dataset_kwargs)
    val_dataset = LocationRetrievalDataset(val_path, **dataset_kwargs)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = None
    if test_path:
        test_dataset = LocationRetrievalDataset(test_path, **dataset_kwargs)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    """Test dataset and dataloader."""
    print("Testing LocationRetrievalDataset...")

    # This is a test - create dummy Parquet file
    import numpy as np

    # Create sample data
    n_samples = 100
    df = pd.DataFrame(
        {
            "search_id": range(n_samples),
            "search_latitude": np.random.uniform(48.0, 48.3, n_samples),
            "search_longitude": np.random.uniform(11.4, 11.7, n_samples),
            "search_year": np.random.randint(2020, 2024, n_samples),
            "search_month": np.random.randint(1, 13, n_samples),
            "search_dayofweek": np.random.randint(0, 7, n_samples),
            "is_weekend": np.random.randint(0, 2, n_samples),
            "is_summer": np.random.randint(0, 2, n_samples),
            "price_per_night": np.random.uniform(50, 300, n_samples),
            "neighborhood_listing_count": np.random.randint(10, 100, n_samples),
            "neighborhood_avg_price": np.random.uniform(100, 200, n_samples),
            "neighborhood_median_price": np.random.uniform(100, 200, n_samples),
            "preferred_room_type": np.random.choice(
                ["Entire home", "Private room", "Shared room"], n_samples
            ),
            "preferred_property_type": np.random.choice(["Apartment", "House", "Loft"], n_samples),
            "booked_neighborhood": np.random.choice(
                ["Altstadt", "Schwabing", "Maxvorstadt"], n_samples
            ),
            "target_lat": np.random.uniform(48.0, 48.3, n_samples),
            "target_lon": np.random.uniform(11.4, 11.7, n_samples),
        }
    )

    # Save to temp file
    temp_path = "/tmp/test_dataset.parquet"
    df.to_parquet(temp_path)

    # Test dataset
    print("\n1. Testing dataset creation...")
    dataset = LocationRetrievalDataset(temp_path)
    print(f"   Dataset length: {len(dataset)}")
    print(f"   Continuous cols: {dataset.continuous_cols}")
    print(f"   Categorical cols: {dataset.categorical_cols}")

    # Test __getitem__
    print("\n2. Testing __getitem__...")
    sample = dataset[0]
    print(f"   Continuous shape: {sample['continuous'].shape}")
    print(f"   Categorical shape: {sample['categorical'].shape}")
    print(f"   Targets shape: {sample['targets'].shape}")
    print(f"   Search coords shape: {sample['search_coords'].shape}")

    # Test dataloader
    print("\n3. Testing dataloader...")
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    batch = next(iter(loader))
    print(f"   Batch continuous shape: {batch['continuous'].shape}")
    print(f"   Batch categorical shape: {batch['categorical'].shape}")
    print(f"   Batch targets shape: {batch['targets'].shape}")

    print("\n✓ Dataset tests passed!")
