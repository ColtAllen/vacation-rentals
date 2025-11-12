"""
Unit tests for data loading functionality.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from data.load_data import clean_listings, clean_price, load_listings, load_reviews


def test_clean_price():
    """Test price cleaning function."""
    assert clean_price("$100.00") == 100.0
    assert clean_price("$1,234.56") == 1234.56
    assert clean_price("") == 0.0
    assert clean_price(np.nan) == 0.0
    assert clean_price("invalid") == 0.0


def test_clean_listings():
    """Test listings cleaning."""
    # Create sample dataframe
    df = pd.DataFrame(
        {
            "price": ["$100.00", "$200.00", "$0.00", np.nan],
            "latitude": [48.1, 48.2, 48.3, np.nan],
            "longitude": [11.5, 11.6, 11.7, 11.8],
            "accommodates": [2, 4, 6, 8],
            "room_type": ["Entire home", "Private room", np.nan, "Shared room"],
            "property_type": ["Apartment", "House", "Condo", np.nan],
            "bedrooms": [1, 2, np.nan, 3],
        }
    )

    cleaned = clean_listings(df)

    # Should remove rows with price <= 0 or missing coordinates
    assert len(cleaned) == 2
    assert all(cleaned["price_clean"] > 0)
    assert all(~cleaned["latitude"].isna())
    assert all(~cleaned["longitude"].isna())


def test_load_listings():
    """Test loading listings (integration test)."""
    try:
        listings = load_listings()
        assert isinstance(listings, pd.DataFrame)
        assert len(listings) > 0
        assert "latitude" in listings.columns
        assert "longitude" in listings.columns
    except FileNotFoundError:
        pytest.skip("Data file not found")


def test_load_reviews():
    """Test loading reviews (integration test)."""
    try:
        reviews = load_reviews()
        assert isinstance(reviews, pd.DataFrame)
        assert len(reviews) > 0
        assert "date" in reviews.columns
        assert "listing_id" in reviews.columns
    except FileNotFoundError:
        pytest.skip("Data file not found")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
