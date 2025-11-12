"""
Feature engineering for location retrieval model.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.preprocessing import LabelEncoder
import json


class FeatureEngineer:
    """Extract and encode features from listings and searches."""
    
    def __init__(self):
        self.label_encoders = {}
        self.amenity_columns = []
        self.is_fitted = False
        
    def extract_amenities(self, amenities_str: str) -> List[str]:
        """Parse amenities from JSON string."""
        if pd.isna(amenities_str):
            return []
        
        try:
            # Try parsing as JSON array
            amenities = json.loads(amenities_str)
            return [a.strip().lower() for a in amenities]
        except:
            # Fallback: split by comma
            return [a.strip().lower() for a in str(amenities_str).split(',')]
    
    def fit_amenities(self, listings_df: pd.DataFrame, top_n: int = 15):
        """
        Identify top N amenities to use as binary features.
        
        Args:
            listings_df: Listings dataframe with amenities column
            top_n: Number of top amenities to keep
        """
        # Extract all amenities
        all_amenities = []
        for amenities_str in listings_df['amenities']:
            all_amenities.extend(self.extract_amenities(amenities_str))
        
        # Count and get top N
        amenity_counts = pd.Series(all_amenities).value_counts()
        self.amenity_columns = amenity_counts.head(top_n).index.tolist()
        
        print(f"Selected top {len(self.amenity_columns)} amenities:")
        print(self.amenity_columns[:5], "...")
    
    def encode_amenities(self, amenities_str: str) -> Dict[str, int]:
        """
        Encode amenities as binary features.
        
        Args:
            amenities_str: JSON string of amenities
            
        Returns:
            Dictionary of amenity_name: 1/0
        """
        amenities = self.extract_amenities(amenities_str)
        return {
            f"amenity_{amenity}": int(amenity in amenities)
            for amenity in self.amenity_columns
        }
    
    def fit(self, listings_df: pd.DataFrame):
        """
        Fit encoders on listings data.
        
        Args:
            listings_df: Cleaned listings dataframe
        """
        # Fit room_type encoder
        self.label_encoders['room_type'] = LabelEncoder()
        self.label_encoders['room_type'].fit(listings_df['room_type'])
        
        # Fit property_type encoder (take top categories)
        property_counts = listings_df['property_type'].value_counts()
        top_properties = property_counts.head(10).index.tolist()
        listings_df['property_type_grouped'] = listings_df['property_type'].apply(
            lambda x: x if x in top_properties else 'Other'
        )
        self.label_encoders['property_type'] = LabelEncoder()
        self.label_encoders['property_type'].fit(listings_df['property_type_grouped'])
        
        # Fit amenities
        self.fit_amenities(listings_df)
        
        self.is_fitted = True
        print("Feature engineer fitted successfully")
    
    def encode_listing_features(self, listing: pd.Series) -> Dict[str, float]:
        """
        Extract features from a single listing.
        
        Args:
            listing: Single row from listings dataframe
            
        Returns:
            Dictionary of feature_name: value
        """
        features = {}
        
        # Location
        features['listing_latitude'] = float(listing['latitude'])
        features['listing_longitude'] = float(listing['longitude'])
        
        # Property characteristics
        features['accommodates'] = float(listing['accommodates'])
        features['bedrooms'] = float(listing['bedrooms'])
        features['price'] = float(listing['price_clean'])
        
        # Categorical (will be encoded as integers)
        features['room_type_encoded'] = int(
            self.label_encoders['room_type'].transform([listing['room_type']])[0]
        )
        
        # Property type
        property_type = listing['property_type']
        property_counts = self.label_encoders['property_type'].classes_
        if property_type not in property_counts:
            property_type = 'Other'
        features['property_type_encoded'] = int(
            self.label_encoders['property_type'].transform([property_type])[0]
        )
        
        # Amenities
        if 'amenities' in listing:
            amenity_features = self.encode_amenities(listing['amenities'])
            features.update(amenity_features)
        else:
            # Fill with zeros if not available
            for amenity in self.amenity_columns:
                features[f"amenity_{amenity}"] = 0
        
        return features
    
    def create_search_features(
        self,
        search_lat: float,
        search_lng: float,
        num_guests: int,
        stay_length: int,
        price_min: float,
        price_max: float,
        search_date: pd.Timestamp,
        location_type: str = 'neighborhood'
    ) -> Dict[str, float]:
        """
        Create features for a search query.
        
        Args:
            search_lat: Latitude of search center
            search_lng: Longitude of search center
            num_guests: Number of guests
            stay_length: Stay length in days
            price_min: Minimum price filter
            price_max: Maximum price filter
            search_date: Date of search
            location_type: Type of location (city/neighborhood/address)
            
        Returns:
            Dictionary of feature_name: value
        """
        features = {}
        
        # Continuous features
        features['search_latitude'] = float(search_lat)
        features['search_longitude'] = float(search_lng)
        features['num_guests'] = float(num_guests)
        features['stay_length_days'] = float(stay_length)
        features['price_min'] = float(price_min)
        features['price_max'] = float(price_max)
        
        # Cyclical time encoding
        day_of_year = search_date.dayofyear
        features['season_cos'] = np.cos(2 * np.pi * day_of_year / 365)
        features['season_sin'] = np.sin(2 * np.pi * day_of_year / 365)
        
        # Location type (encoded)
        location_types = ['country', 'city', 'neighborhood', 'address', 'poi']
        features['location_type_encoded'] = float(location_types.index(location_type))
        
        return features
    
    def combine_features(
        self,
        search_features: Dict[str, float],
        listing_features: Dict[str, float] = None
    ) -> Dict[str, float]:
        """
        Combine search and listing features for training.
        
        Args:
            search_features: Features from search query
            listing_features: Features from target listing (optional, for training)
            
        Returns:
            Combined feature dictionary
        """
        combined = search_features.copy()
        
        if listing_features:
            # For training: add listing location as target
            combined['target_latitude'] = listing_features['listing_latitude']
            combined['target_longitude'] = listing_features['listing_longitude']
        
        return combined
    
    def get_continuous_features(self) -> List[str]:
        """Get list of continuous feature names."""
        return [
            'search_latitude',
            'search_longitude',
            'num_guests',
            'stay_length_days',
            'price_min',
            'price_max',
            'season_cos',
            'season_sin',
            'location_type_encoded'
        ]
    
    def get_categorical_features(self) -> List[str]:
        """Get list of categorical feature names."""
        categorical = ['room_type_encoded', 'property_type_encoded']
        categorical.extend([f"amenity_{a}" for a in self.amenity_columns])
        return categorical


if __name__ == "__main__":
    # Test feature engineering
    from load_data import load_and_prepare_data
    
    listings, reviews, bookings = load_and_prepare_data()
    
    # Initialize and fit feature engineer
    fe = FeatureEngineer()
    fe.fit(listings)
    
    # Test on a sample listing
    sample_listing = listings.iloc[0]
    listing_features = fe.encode_listing_features(sample_listing)
    print("\nListing features:")
    print(listing_features)
    
    # Test search features
    search_features = fe.create_search_features(
        search_lat=48.1351,  # Munich center
        search_lng=11.5820,
        num_guests=2,
        stay_length=5,
        price_min=50.0,
        price_max=200.0,
        search_date=pd.Timestamp('2024-06-15'),
        location_type='city'
    )
    print("\nSearch features:")
    print(search_features)
    
    # Combine
    combined = fe.combine_features(search_features, listing_features)
    print(f"\nCombined features: {len(combined)} total")

