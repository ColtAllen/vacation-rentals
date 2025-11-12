"""
Unit tests for feature engineering.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from data.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_listings():
    """Create sample listings dataframe."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "latitude": [48.1, 48.2, 48.3],
            "longitude": [11.5, 11.6, 11.7],
            "accommodates": [2, 4, 6],
            "bedrooms": [1, 2, 3],
            "price_clean": [100.0, 200.0, 300.0],
            "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
            "property_type": ["Apartment", "House", "Apartment"],
            "amenities": ['["wifi", "kitchen"]', '["wifi"]', '["kitchen", "parking"]'],
        }
    )


def test_feature_engineer_fit(sample_listings):
    """Test fitting feature engineer."""
    fe = FeatureEngineer()
    fe.fit(sample_listings)

    assert fe.is_fitted
    assert "room_type" in fe.label_encoders
    assert "property_type" in fe.label_encoders
    assert len(fe.amenity_columns) > 0


def test_encode_listing_features(sample_listings):
    """Test encoding listing features."""
    fe = FeatureEngineer()
    fe.fit(sample_listings)

    listing = sample_listings.iloc[0]
    features = fe.encode_listing_features(listing)

    assert "listing_latitude" in features
    assert "listing_longitude" in features
    assert "accommodates" in features
    assert "price" in features
    assert "room_type_encoded" in features


def test_create_search_features():
    """Test creating search features."""
    fe = FeatureEngineer()

    features = fe.create_search_features(
        search_lat=48.1351,
        search_lng=11.5820,
        num_guests=2,
        stay_length=5,
        price_min=50.0,
        price_max=200.0,
        search_date=pd.Timestamp("2024-06-15"),
        location_type="city",
    )

    assert "search_latitude" in features
    assert "search_longitude" in features
    assert "num_guests" in features
    assert "stay_length_days" in features
    assert "season_cos" in features
    assert "season_sin" in features

    # Check cyclical encoding
    assert -1 <= features["season_cos"] <= 1
    assert -1 <= features["season_sin"] <= 1


def test_get_continuous_features():
    """Test getting continuous feature names."""
    fe = FeatureEngineer()
    cont_features = fe.get_continuous_features()

    assert isinstance(cont_features, list)
    assert len(cont_features) == 9
    assert "search_latitude" in cont_features
    assert "num_guests" in cont_features


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
