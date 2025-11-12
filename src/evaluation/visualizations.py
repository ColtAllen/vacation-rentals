"""
Visualization tools for location retrieval results.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
import folium
from folium import plugins


def plot_prediction_on_map(
    search_lat: float,
    search_lng: float,
    target_lat: float,
    target_lng: float,
    pred_box: Tuple[float, float, float, float],
    title: str = "Location Retrieval Prediction",
    save_path: Path = None
):
    """
    Plot a single prediction on a matplotlib map.
    
    Args:
        search_lat: Search center latitude
        search_lng: Search center longitude
        target_lat: Target (booked) listing latitude
        target_lng: Target (booked) listing longitude
        pred_box: Predicted bounding box (lat_min, lng_min, lat_max, lng_max)
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot predicted box
    lat_min, lng_min, lat_max, lng_max = pred_box
    box_width = lng_max - lng_min
    box_height = lat_max - lat_min
    
    rect = patches.Rectangle(
        (lng_min, lat_min),
        box_width,
        box_height,
        linewidth=2,
        edgecolor='blue',
        facecolor='lightblue',
        alpha=0.3,
        label='Predicted Area'
    )
    ax.add_patch(rect)
    
    # Plot search center
    ax.plot(search_lng, search_lat, 'go', markersize=12,
            label='Search Center', zorder=5)
    
    # Plot target listing
    ax.plot(target_lng, target_lat, 'r*', markersize=15,
            label='Booked Listing', zorder=5)
    
    # Set limits with some padding
    padding = max(box_width, box_height) * 0.2
    ax.set_xlim(lng_min - padding, lng_max + padding)
    ax.set_ylim(lat_min - padding, lat_max + padding)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.close()


def plot_multiple_predictions(
    predictions_list: List[Dict],
    save_path: Path = None
):
    """
    Plot multiple predictions in a grid.
    
    Args:
        predictions_list: List of dicts with keys:
            'search_lat', 'search_lng', 'target_lat', 'target_lng', 'pred_box'
        save_path: Path to save figure
    """
    n_preds = len(predictions_list)
    n_cols = 3
    n_rows = (n_preds + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, pred_dict in enumerate(predictions_list):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        search_lat = pred_dict['search_lat']
        search_lng = pred_dict['search_lng']
        target_lat = pred_dict['target_lat']
        target_lng = pred_dict['target_lng']
        lat_min, lng_min, lat_max, lng_max = pred_dict['pred_box']
        
        # Plot box
        box_width = lng_max - lng_min
        box_height = lat_max - lat_min
        rect = patches.Rectangle(
            (lng_min, lat_min),
            box_width,
            box_height,
            linewidth=1.5,
            edgecolor='blue',
            facecolor='lightblue',
            alpha=0.3
        )
        ax.add_patch(rect)
        
        # Plot points
        ax.plot(search_lng, search_lat, 'go', markersize=8, zorder=5)
        ax.plot(target_lng, target_lat, 'r*', markersize=12, zorder=5)
        
        # Set limits
        padding = max(box_width, box_height) * 0.2
        ax.set_xlim(lng_min - padding, lng_max + padding)
        ax.set_ylim(lat_min - padding, lat_max + padding)
        
        ax.set_xlabel('Longitude', fontsize=9)
        ax.set_ylabel('Latitude', fontsize=9)
        ax.set_title(f"Prediction {idx+1}", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    # Hide empty subplots
    for idx in range(n_preds, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.close()


def plot_uncertainty_comparison(
    mean_box: Tuple[float, float, float, float],
    ucb_box: Tuple[float, float, float, float],
    search_lat: float,
    search_lng: float,
    target_lat: float,
    target_lng: float,
    title: str = "Mean vs UCB Exploration",
    save_path: Path = None
):
    """
    Plot comparison of mean prediction vs UCB prediction.
    
    Args:
        mean_box: Mean prediction box (lat_min, lng_min, lat_max, lng_max)
        ucb_box: UCB prediction box (lat_min, lng_min, lat_max, lng_max)
        search_lat: Search center latitude
        search_lng: Search center longitude
        target_lat: Target listing latitude
        target_lng: Target listing longitude
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot UCB box (larger, outer)
    ucb_lat_min, ucb_lng_min, ucb_lat_max, ucb_lng_max = ucb_box
    ucb_width = ucb_lng_max - ucb_lng_min
    ucb_height = ucb_lat_max - ucb_lat_min
    
    rect_ucb = patches.Rectangle(
        (ucb_lng_min, ucb_lat_min),
        ucb_width,
        ucb_height,
        linewidth=2,
        edgecolor='red',
        facecolor='pink',
        alpha=0.2,
        label='UCB Prediction (Exploration)',
        linestyle='--'
    )
    ax.add_patch(rect_ucb)
    
    # Plot mean box (smaller, inner)
    mean_lat_min, mean_lng_min, mean_lat_max, mean_lng_max = mean_box
    mean_width = mean_lng_max - mean_lng_min
    mean_height = mean_lat_max - mean_lat_min
    
    rect_mean = patches.Rectangle(
        (mean_lng_min, mean_lat_min),
        mean_width,
        mean_height,
        linewidth=2,
        edgecolor='blue',
        facecolor='lightblue',
        alpha=0.3,
        label='Mean Prediction (Exploitation)'
    )
    ax.add_patch(rect_mean)
    
    # Plot points
    ax.plot(search_lng, search_lat, 'go', markersize=12,
            label='Search Center', zorder=5)
    ax.plot(target_lng, target_lat, 'r*', markersize=15,
            label='Booked Listing', zorder=5)
    
    # Set limits
    padding = max(ucb_width, ucb_height) * 0.15
    ax.set_xlim(ucb_lng_min - padding, ucb_lng_max + padding)
    ax.set_ylim(ucb_lat_min - padding, ucb_lat_max + padding)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Add expansion ratio annotation
    mean_area = mean_width * mean_height
    ucb_area = ucb_width * ucb_height
    expansion = ucb_area / mean_area if mean_area > 0 else 0
    
    ax.text(0.02, 0.02, f'Expansion: {expansion:.2f}x',
            transform=ax.transAxes,
            fontsize=11,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.close()


def create_interactive_map(
    predictions_df: pd.DataFrame,
    center_lat: float = 48.1351,
    center_lng: float = 11.5820,
    save_path: Path = None
) -> folium.Map:
    """
    Create an interactive Folium map with predictions.
    
    Args:
        predictions_df: DataFrame with columns:
            'search_lat', 'search_lng', 'target_lat', 'target_lng',
            'pred_lat_min', 'pred_lng_min', 'pred_lat_max', 'pred_lng_max'
        center_lat: Map center latitude (default: Munich)
        center_lng: Map center longitude (default: Munich)
        save_path: Path to save HTML map
        
    Returns:
        Folium Map object
    """
    # Create map
    m = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Add predicted boxes and points
    for idx, row in predictions_df.iterrows():
        # Predicted box
        bounds = [
            [row['pred_lat_min'], row['pred_lng_min']],
            [row['pred_lat_max'], row['pred_lng_max']]
        ]
        
        folium.Rectangle(
            bounds=bounds,
            color='blue',
            fill=True,
            fillColor='lightblue',
            fillOpacity=0.2,
            weight=2,
            popup=f"Prediction {idx}"
        ).add_to(m)
        
        # Search center
        folium.CircleMarker(
            location=[row['search_lat'], row['search_lng']],
            radius=5,
            color='green',
            fill=True,
            fillColor='green',
            fillOpacity=0.7,
            popup=f"Search {idx}"
        ).add_to(m)
        
        # Target listing
        folium.Marker(
            location=[row['target_lat'], row['target_lng']],
            icon=folium.Icon(color='red', icon='star'),
            popup=f"Booking {idx}"
        ).add_to(m)
    
    # Save to HTML
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(save_path))
        print(f"Saved interactive map to {save_path}")
    
    return m


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Path = None
):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Dictionary with 'train_loss' and 'val_loss'
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training History', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")
    
    plt.close()


def plot_area_distribution(
    areas_km2: np.ndarray,
    title: str = "Distribution of Predicted Areas",
    save_path: Path = None
):
    """
    Plot histogram of predicted area sizes.
    
    Args:
        areas_km2: Array of area sizes in km²
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(areas_km2, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(areas_km2), color='red', linestyle='--',
               linewidth=2, label=f'Mean: {np.mean(areas_km2):.1f} km²')
    ax.axvline(np.median(areas_km2), color='green', linestyle='--',
               linewidth=2, label=f'Median: {np.median(areas_km2):.1f} km²')
    
    ax.set_xlabel('Area (km²)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved area distribution plot to {save_path}")
    
    plt.close()


if __name__ == "__main__":
    print("Testing visualization functions...")
    
    # Create sample data
    np.random.seed(42)
    
    # Single prediction
    print("\n1. Testing single prediction plot...")
    plot_prediction_on_map(
        search_lat=48.1351,
        search_lng=11.5820,
        target_lat=48.1451,
        target_lng=11.5920,
        pred_box=(48.130, 11.570, 48.150, 11.600),
        title="Sample Prediction - Munich City Center",
        save_path=Path("test_single_pred.png")
    )
    
    # Uncertainty comparison
    print("\n2. Testing uncertainty comparison plot...")
    plot_uncertainty_comparison(
        mean_box=(48.135, 11.575, 48.145, 11.590),
        ucb_box=(48.130, 11.570, 48.150, 11.595),
        search_lat=48.1351,
        search_lng=11.5820,
        target_lat=48.1401,
        target_lng=11.5850,
        save_path=Path("test_uncertainty.png")
    )
    
    # Training history
    print("\n3. Testing training history plot...")
    history = {
        'train_loss': list(np.linspace(1.0, 0.1, 50) + np.random.rand(50) * 0.05),
        'val_loss': list(np.linspace(1.0, 0.15, 50) + np.random.rand(50) * 0.08),
    }
    plot_training_history(history, save_path=Path("test_history.png"))
    
    # Area distribution
    print("\n4. Testing area distribution plot...")
    areas = np.random.lognormal(2, 1, 1000)
    plot_area_distribution(areas, save_path=Path("test_areas.png"))
    
    print("\n✓ Visualization tests passed!")

