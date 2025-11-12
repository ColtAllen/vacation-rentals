"""
Load and process raw data from Inside Airbnb.
"""
import gzip
import pandas as pd
from pathlib import Path
from typing import Tuple


def load_listings(data_path: Path = None) -> pd.DataFrame:
    """
    Load listings data from compressed CSV.
    
    Args:
        data_path: Path to the .gz file. If None, uses default path.
        
    Returns:
        DataFrame with listing information
    """
    if data_path is None:
        data_path = Path(__file__).parents[2] / "data" / "raw" / "listings_munich.csv.gz"
    
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        df = pd.read_csv(f)
    
    print(f"Loaded {len(df)} listings")
    return df


def load_reviews(data_path: Path = None) -> pd.DataFrame:
    """
    Load reviews data from compressed CSV.
    
    Args:
        data_path: Path to the .gz file. If None, uses default path.
        
    Returns:
        DataFrame with review information
    """
    if data_path is None:
        data_path = Path(__file__).parents[2] / "data" / "raw" / "reviews_munich.csv.gz"
    
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        df = pd.read_csv(f)
    
    # Parse date column
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"Loaded {len(df)} reviews")
    return df


def clean_price(price_str: str) -> float:
    """
    Clean price string to float.
    
    Args:
        price_str: Price string like '$100.00'
        
    Returns:
        Float price value
    """
    if pd.isna(price_str):
        return 0.0
    
    # Remove $ and commas
    price_clean = str(price_str).replace('$', '').replace(',', '')
    try:
        return float(price_clean)
    except ValueError:
        return 0.0


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess listings data.
    
    Args:
        df: Raw listings dataframe
        
    Returns:
        Cleaned listings dataframe
    """
    df = df.copy()
    
    # Clean price
    df['price_clean'] = df['price'].apply(clean_price)
    
    # Filter out invalid listings
    df = df[df['price_clean'] > 0].copy()
    df = df[~df['latitude'].isna()].copy()
    df = df[~df['longitude'].isna()].copy()
    
    # Extract numeric from accommodates
    df['accommodates'] = pd.to_numeric(df['accommodates'], errors='coerce').fillna(1)
    
    # Clean room_type
    df['room_type'] = df['room_type'].fillna('Unknown')
    
    # Clean property_type
    df['property_type'] = df['property_type'].fillna('Unknown')
    
    # Extract bedrooms
    df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce').fillna(1)
    
    print(f"Cleaned to {len(df)} valid listings")
    return df


def get_recent_bookings(
    listings_df: pd.DataFrame,
    reviews_df: pd.DataFrame,
    days_back: int = 90
) -> pd.DataFrame:
    """
    Get listings with recent reviews (proxy for bookings).
    
    Args:
        listings_df: Cleaned listings dataframe
        reviews_df: Reviews dataframe with dates
        days_back: Only include reviews from last N days
        
    Returns:
        DataFrame with listing_id, review_date, and listing details
    """
    # Get recent reviews
    cutoff_date = reviews_df['date'].max() - pd.Timedelta(days=days_back)
    recent_reviews = reviews_df[reviews_df['date'] >= cutoff_date].copy()
    
    # Merge with listings
    bookings = recent_reviews.merge(
        listings_df,
        left_on='listing_id',
        right_on='id',
        how='inner'
    )
    
    print(f"Found {len(bookings)} recent bookings (reviews as proxy)")
    return bookings


def load_and_prepare_data(days_back: int = 90) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and prepare all data for modeling.
    
    Args:
        days_back: Only include reviews from last N days
        
    Returns:
        Tuple of (listings_df, reviews_df, bookings_df)
    """
    # Load raw data
    listings_raw = load_listings()
    reviews_raw = load_reviews()
    
    # Clean listings
    listings_clean = clean_listings(listings_raw)
    
    # Get recent bookings
    bookings = get_recent_bookings(listings_clean, reviews_raw, days_back)
    
    return listings_clean, reviews_raw, bookings


if __name__ == "__main__":
    # Test loading
    listings, reviews, bookings = load_and_prepare_data()
    
    print("\nListings shape:", listings.shape)
    print("Reviews shape:", reviews.shape)
    print("Bookings shape:", bookings.shape)
    
    print("\nKey columns in listings:")
    print(listings[['id', 'latitude', 'longitude', 'price_clean', 'accommodates', 'room_type']].head())

