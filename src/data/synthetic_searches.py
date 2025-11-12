"""
Generate synthetic search-booking pairs for training.
"""
import numpy as np
import pandas as pd
from typing import Tuple, List
from pathlib import Path
import json


class SyntheticSearchGenerator:
    """Generate realistic search queries that lead to bookings."""
    
    def __init__(self, listings_df: pd.DataFrame, bookings_df: pd.DataFrame):
        """
        Initialize generator with listings and bookings data.
        
        Args:
            listings_df: Clean listings dataframe
            bookings_df: Recent bookings dataframe
        """
        self.listings = listings_df
        self.bookings = bookings_df
        
        # Calculate city center (Munich)
        self.city_center_lat = listings_df['latitude'].median()
        self.city_center_lng = listings_df['longitude'].median()
        
        # Get neighborhood centers
        self.neighborhood_centers = self._compute_neighborhood_centers()
        
        print(f"Initialized generator with {len(listings_df)} listings and {len(bookings_df)} bookings")
        print(f"City center: ({self.city_center_lat:.4f}, {self.city_center_lng:.4f})")
    
    def _compute_neighborhood_centers(self) -> pd.DataFrame:
        """Compute center coordinates for each neighborhood."""
        if 'neighbourhood_cleansed' in self.listings.columns:
            centers = self.listings.groupby('neighbourhood_cleansed').agg({
                'latitude': 'mean',
                'longitude': 'mean',
                'id': 'count'
            }).rename(columns={'id': 'listing_count'})
            return centers
        return pd.DataFrame()
    
    def _add_noise_to_location(
        self,
        lat: float,
        lng: float,
        noise_km: float = 2.0
    ) -> Tuple[float, float]:
        """
        Add random noise to location to simulate search variability.
        
        Args:
            lat: Latitude
            lng: Longitude  
            noise_km: Standard deviation of noise in km
            
        Returns:
            Noisy (lat, lng)
        """
        # Approximate: 1 degree latitude = 111 km, 1 degree longitude = 111*cos(lat) km
        lat_noise = np.random.normal(0, noise_km / 111.0)
        lng_noise = np.random.normal(0, noise_km / (111.0 * np.cos(np.radians(lat))))
        
        return lat + lat_noise, lng + lng_noise
    
    def _sample_search_location(self) -> Tuple[float, float, str]:
        """
        Sample a realistic search location.
        
        Returns:
            (latitude, longitude, location_type)
        """
        # 50% searches at city center
        # 40% searches at neighborhood centers
        # 10% searches near random listings
        
        rand = np.random.random()
        
        if rand < 0.5:
            # City center search
            lat, lng = self._add_noise_to_location(
                self.city_center_lat,
                self.city_center_lng,
                noise_km=5.0
            )
            return lat, lng, 'city'
        
        elif rand < 0.9 and len(self.neighborhood_centers) > 0:
            # Neighborhood search
            neighborhood = self.neighborhood_centers.sample(
                n=1,
                weights='listing_count'
            ).iloc[0]
            lat, lng = self._add_noise_to_location(
                neighborhood['latitude'],
                neighborhood['longitude'],
                noise_km=1.5
            )
            return lat, lng, 'neighborhood'
        
        else:
            # Address/POI search (near a random listing)
            listing = self.listings.sample(n=1).iloc[0]
            lat, lng = self._add_noise_to_location(
                listing['latitude'],
                listing['longitude'],
                noise_km=0.5
            )
            return lat, lng, 'address'
    
    def _sample_guest_count(self, booking: pd.Series) -> int:
        """Sample number of guests based on listing capacity."""
        accommodates = int(booking['accommodates'])
        # Most searches match the accommodation size or slightly under
        return min(accommodates, max(1, int(np.random.normal(accommodates * 0.8, 1.5))))
    
    def _sample_stay_length(self) -> int:
        """Sample stay length (days) from realistic distribution."""
        # Most stays are 2-7 nights, with long tail
        if np.random.random() < 0.7:
            return int(np.random.choice([2, 3, 4, 5, 6, 7], p=[0.1, 0.25, 0.25, 0.2, 0.15, 0.05]))
        else:
            return int(np.random.exponential(5)) + 1
    
    def _sample_price_range(self, booking: pd.Series) -> Tuple[float, float]:
        """
        Sample price range based on booking price.
        
        Args:
            booking: Booking record with price
            
        Returns:
            (price_min, price_max)
        """
        booking_price = booking['price_clean']
        
        # 70% of searches have a range that includes the booking price
        # 30% have no price filter
        if np.random.random() < 0.7:
            # Create range around booking price
            width = booking_price * np.random.uniform(0.3, 0.8)
            price_min = max(0, booking_price - width/2)
            price_max = booking_price + width/2
        else:
            # No price filter (use wide range)
            price_min = 0.0
            price_max = self.listings['price_clean'].quantile(0.95)
        
        return price_min, price_max
    
    def generate_search_for_booking(self, booking: pd.Series) -> Dict:
        """
        Generate a synthetic search that would lead to this booking.
        
        Args:
            booking: Single booking record
            
        Returns:
            Dictionary with search parameters
        """
        # Sample search location (with some noise from booking location)
        search_lat, search_lng, location_type = self._sample_search_location()
        
        # Generate search parameters
        num_guests = self._sample_guest_count(booking)
        stay_length = self._sample_stay_length()
        price_min, price_max = self._sample_price_range(booking)
        
        # Use review date as search date (a few days before)
        if 'date' in booking:
            search_date = booking['date'] - pd.Timedelta(days=np.random.randint(1, 14))
        else:
            search_date = pd.Timestamp.now()
        
        return {
            'search_latitude': search_lat,
            'search_longitude': search_lng,
            'location_type': location_type,
            'num_guests': num_guests,
            'stay_length_days': stay_length,
            'price_min': price_min,
            'price_max': price_max,
            'search_date': search_date,
            # Target (booking)
            'target_latitude': booking['latitude'],
            'target_longitude': booking['longitude'],
            'listing_id': booking['id'],
        }
    
    def generate_dataset(
        self,
        n_samples: int = 10000,
        samples_per_booking: int = 1
    ) -> pd.DataFrame:
        """
        Generate synthetic search-booking dataset.
        
        Args:
            n_samples: Target number of samples
            samples_per_booking: Number of searches to generate per booking
            
        Returns:
            DataFrame with search features and targets
        """
        searches = []
        
        # Sample bookings with replacement
        n_bookings = min(n_samples // samples_per_booking, len(self.bookings))
        sampled_bookings = self.bookings.sample(n=n_bookings, replace=True)
        
        print(f"Generating {n_bookings * samples_per_booking} synthetic searches...")
        
        for idx, booking in sampled_bookings.iterrows():
            for _ in range(samples_per_booking):
                search = self.generate_search_for_booking(booking)
                searches.append(search)
        
        df = pd.DataFrame(searches)
        print(f"Generated {len(df)} search-booking pairs")
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, output_path: Path):
        """Save dataset to parquet file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        print(f"Saved dataset to {output_path}")


def generate_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        df: Full dataset
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        random_state: Random seed
        
    Returns:
        (train_df, val_df, test_df)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    # Shuffle
    df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    n = len(df_shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_df = df_shuffled[:train_end]
    val_df = df_shuffled[train_end:val_end]
    test_df = df_shuffled[val_end:]
    
    print(f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    from load_data import load_and_prepare_data
    
    # Load data
    listings, reviews, bookings = load_and_prepare_data(days_back=90)
    
    # Generate synthetic searches
    generator = SyntheticSearchGenerator(listings, bookings)
    
    # Generate dataset
    dataset = generator.generate_dataset(n_samples=20000, samples_per_booking=2)
    
    # Split into train/val/test
    train_df, val_df, test_df = generate_train_val_test_split(dataset)
    
    # Save
    output_dir = Path(__file__).parents[2] / "data" / "processed"
    generator.save_dataset(train_df, output_dir / "munich_train.parquet")
    generator.save_dataset(val_df, output_dir / "munich_val.parquet")
    generator.save_dataset(test_df, output_dir / "munich_test.parquet")
    
    print("\nDataset summary:")
    print(dataset.describe())

