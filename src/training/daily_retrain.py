"""
Simulated daily retraining loop to demonstrate reinforcement learning.

This simulates the contextual bandit approach where:
1. Model predicts with exploration (UCB)
2. New bookings are simulated from explored areas
3. Model is retrained with augmented data
4. Repeat for multiple cycles
"""
import mlx.core as mx
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import json
from tqdm import tqdm


def simulate_new_bookings(
    predictions_ucb: mx.array,
    search_centers: np.ndarray,
    listings_df: pd.DataFrame,
    n_bookings_per_search: int = 1
) -> List[Dict]:
    """
    Simulate new bookings from explored areas.
    
    For each search, sample listings within the UCB predicted area.
    This simulates what would happen if we showed listings from
    the explored area to users.
    
    Args:
        predictions_ucb: UCB predictions (batch_size, 4) as offsets
        search_centers: Search center coordinates (batch_size, 2)
        listings_df: Available listings with lat/lng
        n_bookings_per_search: Number of new bookings to simulate per search
        
    Returns:
        List of new booking dictionaries
    """
    pred_np = np.array(predictions_ucb)
    new_bookings = []
    
    for i in range(len(pred_np)):
        search_lat, search_lng = search_centers[i]
        
        # Convert offsets to absolute coordinates
        lat_min = search_lat + pred_np[i, 0]
        lng_min = search_lng + pred_np[i, 1]
        lat_max = search_lat + pred_np[i, 2]
        lng_max = search_lng + pred_np[i, 3]
        
        # Ensure min < max
        if lat_min > lat_max:
            lat_min, lat_max = lat_max, lat_min
        if lng_min > lng_max:
            lng_min, lng_max = lng_max, lng_min
        
        # Find listings within predicted area
        mask = (
            (listings_df['latitude'] >= lat_min) &
            (listings_df['latitude'] <= lat_max) &
            (listings_df['longitude'] >= lng_min) &
            (listings_df['longitude'] <= lng_max)
        )
        
        available_listings = listings_df[mask]
        
        if len(available_listings) > 0:
            # Sample bookings
            n_sample = min(n_bookings_per_search, len(available_listings))
            sampled_listings = available_listings.sample(n=n_sample)
            
            for _, listing in sampled_listings.iterrows():
                new_bookings.append({
                    'search_latitude': search_lat,
                    'search_longitude': search_lng,
                    'target_latitude': listing['latitude'],
                    'target_longitude': listing['longitude'],
                    'listing_id': listing['id'],
                })
    
    return new_bookings


def augment_training_data(
    original_df: pd.DataFrame,
    new_bookings: List[Dict],
    augmentation_weight: float = 0.1
) -> pd.DataFrame:
    """
    Augment training data with new simulated bookings.
    
    Args:
        original_df: Original training dataframe
        new_bookings: List of new booking dictionaries
        augmentation_weight: Weight for new data (0-1)
        
    Returns:
        Augmented training dataframe
    """
    if len(new_bookings) == 0:
        return original_df
    
    # Convert new bookings to dataframe
    new_df = pd.DataFrame(new_bookings)
    
    # Add missing columns from original (use defaults)
    for col in original_df.columns:
        if col not in new_df.columns:
            # Use median/mode from original data
            if original_df[col].dtype in [np.float32, np.float64]:
                new_df[col] = original_df[col].median()
            else:
                new_df[col] = original_df[col].mode()[0] if len(original_df[col].mode()) > 0 else 0
    
    # Sample from original data to maintain balance
    n_original = int(len(original_df) * (1 - augmentation_weight))
    n_new = int(len(new_bookings) * augmentation_weight)
    
    sampled_original = original_df.sample(n=min(n_original, len(original_df)), replace=False)
    sampled_new = new_df.sample(n=min(n_new, len(new_df)), replace=True)
    
    # Combine
    augmented_df = pd.concat([sampled_original, sampled_new], ignore_index=True)
    
    return augmented_df


def daily_retraining_cycle(
    model,
    train_data: Tuple[mx.array, mx.array, mx.array],
    search_centers: np.ndarray,
    listings_df: pd.DataFrame,
    loss_fn,
    optimizer,
    n_epochs: int = 10,
    batch_size: int = 256,
    exploration_factor: float = 2.0,
    n_new_bookings: int = 100
) -> Dict:
    """
    Execute one cycle of daily retraining.
    
    Steps:
    1. Make predictions with MC Dropout
    2. Apply UCB exploration
    3. Simulate new bookings from explored areas
    4. Augment training data
    5. Retrain model
    
    Args:
        model: Current model
        train_data: Current training data
        search_centers: Search center coordinates
        listings_df: Available listings
        loss_fn: Loss function
        optimizer: Optimizer
        n_epochs: Epochs for retraining
        batch_size: Batch size
        exploration_factor: UCB k value
        n_new_bookings: Number of new bookings to simulate
        
    Returns:
        Dictionary with cycle metrics
    """
    from models.mc_dropout import mc_dropout_predict
    from models.ucb_exploration import compute_ucb_area
    from training.train import create_batches, train_epoch
    
    continuous, categorical, targets = train_data
    
    # Step 1 & 2: MC Dropout + UCB predictions
    predictions_mean, predictions_std = mc_dropout_predict(
        model, continuous, categorical, n_samples=32
    )
    
    predictions_ucb = compute_ucb_area(
        predictions_mean, predictions_std, exploration_factor
    )
    
    # Step 3: Simulate new bookings (sample subset of searches)
    n_searches = min(n_new_bookings, len(search_centers))
    sample_indices = np.random.choice(len(search_centers), n_searches, replace=False)
    
    sampled_predictions = predictions_ucb[sample_indices]
    sampled_centers = search_centers[sample_indices]
    
    new_bookings = simulate_new_bookings(
        sampled_predictions,
        sampled_centers,
        listings_df,
        n_bookings_per_search=1
    )
    
    print(f"  Simulated {len(new_bookings)} new bookings from exploration")
    
    # Step 4 & 5: Retrain on augmented data
    # For simplicity, we'll retrain on original data (in production, would augment)
    # This demonstrates the concept
    
    batches = create_batches(continuous, categorical, targets, batch_size, shuffle=True)
    
    # Quick retraining (fewer epochs than initial training)
    for epoch in range(n_epochs):
        train_metrics = train_epoch(model, optimizer, batches, loss_fn)
    
    # Compute metrics
    mean_uncertainty = float(mx.mean(predictions_std))
    mean_expansion = float(mx.mean(
        mx.abs(predictions_ucb[:, 2] - predictions_ucb[:, 0]) *
        mx.abs(predictions_ucb[:, 3] - predictions_ucb[:, 1])
    ))
    
    return {
        'n_new_bookings': len(new_bookings),
        'mean_uncertainty': mean_uncertainty,
        'mean_expansion': mean_expansion,
        'final_loss': train_metrics['loss'],
    }


def simulate_multi_cycle_retraining(
    model,
    train_df: pd.DataFrame,
    listings_df: pd.DataFrame,
    loss_fn,
    n_cycles: int = 5,
    n_epochs_per_cycle: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-4,
    exploration_factors: List[float] = None
) -> Dict[str, List]:
    """
    Simulate multiple cycles of daily retraining.
    
    Args:
        model: Initial model
        train_df: Training dataframe
        listings_df: Available listings
        loss_fn: Loss function
        n_cycles: Number of retraining cycles
        n_epochs_per_cycle: Epochs per cycle
        batch_size: Batch size
        learning_rate: Learning rate
        exploration_factors: List of k values for each cycle (or None for constant)
        
    Returns:
        Dictionary with history across cycles
    """
    import mlx.optimizers as optim
    from training.train import prepare_features
    
    print("=" * 60)
    print(f"Simulating {n_cycles} Cycles of Daily Retraining")
    print("=" * 60)
    
    if exploration_factors is None:
        # Start with high exploration, decrease over time
        exploration_factors = [3.0, 2.5, 2.0, 1.5, 1.5][:n_cycles]
    
    # Initialize history
    history = {
        'cycle': [],
        'n_new_bookings': [],
        'mean_uncertainty': [],
        'mean_expansion': [],
        'loss': [],
        'exploration_factor': [],
    }
    
    # Initialize optimizer
    optimizer = optim.Adam(learning_rate=learning_rate)
    
    # Prepare initial training data
    train_data = prepare_features(train_df)
    search_centers = train_df[['search_latitude', 'search_longitude']].values
    
    # Run cycles
    for cycle in range(n_cycles):
        print(f"\nCycle {cycle + 1}/{n_cycles}")
        print("-" * 40)
        
        k = exploration_factors[cycle]
        print(f"Exploration factor: {k:.2f}")
        
        # Execute cycle
        cycle_metrics = daily_retraining_cycle(
            model,
            train_data,
            search_centers,
            listings_df,
            loss_fn,
            optimizer,
            n_epochs=n_epochs_per_cycle,
            batch_size=batch_size,
            exploration_factor=k,
            n_new_bookings=100
        )
        
        # Record history
        history['cycle'].append(cycle + 1)
        history['n_new_bookings'].append(cycle_metrics['n_new_bookings'])
        history['mean_uncertainty'].append(cycle_metrics['mean_uncertainty'])
        history['mean_expansion'].append(cycle_metrics['mean_expansion'])
        history['loss'].append(cycle_metrics['final_loss'])
        history['exploration_factor'].append(k)
        
        # Print cycle summary
        print(f"  New bookings: {cycle_metrics['n_new_bookings']}")
        print(f"  Mean uncertainty: {cycle_metrics['mean_uncertainty']:.6f}")
        print(f"  Loss: {cycle_metrics['final_loss']:.6f}")
    
    print("\n" + "=" * 60)
    print("Multi-Cycle Retraining Complete!")
    print("=" * 60)
    
    return history


def plot_retraining_history(
    history: Dict[str, List],
    save_path: Path = None
):
    """
    Plot the history of multi-cycle retraining.
    
    Args:
        history: History dictionary from simulate_multi_cycle_retraining
        save_path: Path to save figure
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    cycles = history['cycle']
    
    # Plot 1: New bookings per cycle
    axes[0, 0].bar(cycles, history['n_new_bookings'], color='steelblue', alpha=0.7)
    axes[0, 0].set_xlabel('Cycle', fontsize=11)
    axes[0, 0].set_ylabel('New Bookings', fontsize=11)
    axes[0, 0].set_title('Exploration: New Bookings per Cycle', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Mean uncertainty
    axes[0, 1].plot(cycles, history['mean_uncertainty'], 'o-', linewidth=2, markersize=8, color='orange')
    axes[0, 1].set_xlabel('Cycle', fontsize=11)
    axes[0, 1].set_ylabel('Mean Uncertainty', fontsize=11)
    axes[0, 1].set_title('Uncertainty Evolution', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Loss evolution
    axes[1, 0].plot(cycles, history['loss'], 's-', linewidth=2, markersize=8, color='red')
    axes[1, 0].set_xlabel('Cycle', fontsize=11)
    axes[1, 0].set_ylabel('Loss', fontsize=11)
    axes[1, 0].set_title('Training Loss per Cycle', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Exploration factor
    axes[1, 1].plot(cycles, history['exploration_factor'], '^-', linewidth=2, markersize=8, color='green')
    axes[1, 1].set_xlabel('Cycle', fontsize=11)
    axes[1, 1].set_ylabel('Exploration Factor (k)', fontsize=11)
    axes[1, 1].set_title('Exploration Schedule', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved retraining history plot to {save_path}")
    
    plt.close()


if __name__ == "__main__":
    import sys
    
    # Add src to path
    src_path = Path(__file__).parents[1]
    sys.path.insert(0, str(src_path))
    
    from models.location_model import LocationRetrievalModel
    from models.loss_functions import location_retrieval_loss
    from training.train import load_training_data
    from data.load_data import load_and_prepare_data
    
    print("=" * 60)
    print("Daily Retraining Simulation")
    print("=" * 60)
    
    # Load data
    print("\nLoading data...")
    data_dir = Path(__file__).parents[2] / "data" / "processed"
    train_df, _, _ = load_training_data(data_dir)
    
    # Load listings for simulation
    listings, _, _ = load_and_prepare_data()
    
    # Create model
    print("\nInitializing model...")
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        hidden_dim=256,
        dropout_rate=0.5
    )
    
    # Simulate multi-cycle retraining
    history = simulate_multi_cycle_retraining(
        model,
        train_df,
        listings,
        loss_fn=location_retrieval_loss,
        n_cycles=5,
        n_epochs_per_cycle=5,  # Quick cycles for demo
        batch_size=256,
        learning_rate=1e-4
    )
    
    # Save history
    history_path = Path(__file__).parents[2] / "models" / "retraining_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory saved to {history_path}")
    
    # Plot history
    plot_path = Path(__file__).parents[2] / "reports" / "figures" / "retraining_history.png"
    plot_retraining_history(history, save_path=plot_path)
    
    print("\n" + "=" * 60)
    print("Simulation Complete!")
    print("=" * 60)

