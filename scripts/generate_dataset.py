"""
Script to generate the synthetic search-booking dataset.
Run this to create training data.
"""
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))

from data.load_data import load_and_prepare_data
from data.synthetic_searches import SyntheticSearchGenerator, generate_train_val_test_split


def main():
    """Generate and save synthetic dataset."""
    print("=" * 60)
    print("Generating Synthetic Search-Booking Dataset")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading Munich data...")
    listings, reviews, bookings = load_and_prepare_data(days_back=90)
    
    # Initialize generator
    print("\n2. Initializing synthetic search generator...")
    generator = SyntheticSearchGenerator(listings, bookings)
    
    # Generate dataset (20K samples)
    print("\n3. Generating synthetic searches...")
    dataset = generator.generate_dataset(n_samples=20000, samples_per_booking=2)
    
    # Split into train/val/test
    print("\n4. Splitting into train/val/test...")
    train_df, val_df, test_df = generate_train_val_test_split(dataset)
    
    # Save
    print("\n5. Saving datasets...")
    output_dir = Path(__file__).parents[1] / "data" / "processed"
    generator.save_dataset(train_df, output_dir / "munich_train.parquet")
    generator.save_dataset(val_df, output_dir / "munich_val.parquet")
    generator.save_dataset(test_df, output_dir / "munich_test.parquet")
    
    # Summary
    print("\n" + "=" * 60)
    print("Dataset Generation Complete!")
    print("=" * 60)
    print(f"\nTrain set: {len(train_df)} samples")
    print(f"Val set:   {len(val_df)} samples")
    print(f"Test set:  {len(test_df)} samples")
    print(f"\nFiles saved to: {output_dir}")
    
    print("\nFeature summary:")
    print(dataset.describe())


if __name__ == "__main__":
    main()

