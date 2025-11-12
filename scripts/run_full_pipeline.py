"""
Complete end-to-end pipeline for location retrieval project.

Runs:
1. Dataset generation
2. Model training
3. Evaluation
4. Daily retraining simulation
5. Visualization generation
"""
import sys
from pathlib import Path
import json

# Add src to path
src_path = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(src_path))


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70 + "\n")


def main():
    """Run the complete pipeline."""
    print_section("VACATION RENTAL LOCATION RETRIEVAL - FULL PIPELINE")
    
    # Step 1: Generate dataset
    print_section("Step 1: Generating Synthetic Dataset")
    from data.load_data import load_and_prepare_data
    from data.synthetic_searches import SyntheticSearchGenerator, generate_train_val_test_split
    
    print("Loading Munich data...")
    listings, reviews, bookings = load_and_prepare_data(days_back=90)
    
    print("\nGenerating synthetic searches...")
    generator = SyntheticSearchGenerator(listings, bookings)
    dataset = generator.generate_dataset(n_samples=20000, samples_per_booking=2)
    
    print("\nSplitting into train/val/test...")
    train_df, val_df, test_df = generate_train_val_test_split(dataset)
    
    output_dir = Path(__file__).parents[1] / "data" / "processed"
    generator.save_dataset(train_df, output_dir / "munich_train.parquet")
    generator.save_dataset(val_df, output_dir / "munich_val.parquet")
    generator.save_dataset(test_df, output_dir / "munich_test.parquet")
    
    print(f"\n✓ Dataset generation complete!")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(test_df)} samples")
    
    # Step 2: Train model
    print_section("Step 2: Training Location Retrieval Model")
    from models.location_model import LocationRetrievalModel
    from models.loss_functions import location_retrieval_loss
    from training.train import prepare_features, train_model
    
    print("Preparing features...")
    train_data = prepare_features(train_df)
    val_data = prepare_features(val_df)
    
    print("\nInitializing model...")
    model = LocationRetrievalModel(
        n_continuous=9,
        n_categorical=19,
        hidden_dim=256,
        dropout_rate=0.5
    )
    
    print("\nTraining model...")
    save_path = Path(__file__).parents[1] / "models" / "location_retrieval_model.npz"
    history = train_model(
        model,
        train_data,
        val_data,
        loss_fn=location_retrieval_loss,
        n_epochs=50,
        batch_size=256,
        learning_rate=1e-4,
        patience=10,
        save_path=save_path
    )
    
    # Save training history
    history_path = Path(__file__).parents[1] / "models" / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n✓ Training complete!")
    print(f"  Final train loss: {history['train_loss'][-1]:.6f}")
    print(f"  Final val loss:   {history['val_loss'][-1]:.6f}")
    
    # Step 3: Evaluate
    print_section("Step 3: Evaluating Model Performance")
    from evaluation.metrics import evaluate_model_comprehensive, print_evaluation_report
    
    test_data = prepare_features(test_df)
    search_centers = test_df[['search_latitude', 'search_longitude']].values
    
    print("Running comprehensive evaluation...")
    results = evaluate_model_comprehensive(
        model,
        test_data,
        search_centers,
        n_mc_samples=32,
        exploration_factor=2.0
    )
    
    # Print and save results
    print_evaluation_report(results)
    
    results_path = Path(__file__).parents[1] / "models" / "evaluation_results.json"
    
    def convert_to_json_serializable(obj):
        import numpy as np
        if isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        else:
            return obj
    
    results_json = convert_to_json_serializable(results)
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n✓ Evaluation complete! Results saved to {results_path}")
    
    # Step 4: Simulate daily retraining
    print_section("Step 4: Simulating Daily Retraining (RL Loop)")
    from training.daily_retrain import simulate_multi_cycle_retraining
    
    print("Running 5 cycles of retraining...")
    retrain_history = simulate_multi_cycle_retraining(
        model,
        train_df,
        listings,
        loss_fn=location_retrieval_loss,
        n_cycles=5,
        n_epochs_per_cycle=5,
        batch_size=256,
        learning_rate=1e-4
    )
    
    # Save retraining history
    retrain_path = Path(__file__).parents[1] / "models" / "retraining_history.json"
    with open(retrain_path, 'w') as f:
        json.dump(retrain_history, f, indent=2)
    
    print(f"\n✓ Retraining simulation complete!")
    
    # Step 5: Generate visualizations
    print_section("Step 5: Generating Visualizations")
    from evaluation.visualizations import (
        plot_training_history,
        plot_prediction_on_map
    )
    from training.daily_retrain import plot_retraining_history
    import mlx.core as mx
    import numpy as np
    
    figures_dir = Path(__file__).parents[1] / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Training history plot
    print("  Creating training history plot...")
    plot_training_history(
        history,
        save_path=figures_dir / "training_history.png"
    )
    
    # Retraining history plot
    print("  Creating retraining history plot...")
    plot_retraining_history(
        retrain_history,
        save_path=figures_dir / "retraining_history.png"
    )
    
    # Example prediction plot
    print("  Creating example prediction plot...")
    test_sample = test_df.iloc[0]
    continuous, categorical, _ = prepare_features(test_df.iloc[:1])
    
    model.eval()
    pred = model(continuous, categorical)
    pred_np = np.array(pred[0])
    
    search_lat = test_sample['search_latitude']
    search_lng = test_sample['search_longitude']
    
    pred_box = (
        search_lat + pred_np[0],
        search_lng + pred_np[1],
        search_lat + pred_np[2],
        search_lng + pred_np[3]
    )
    
    plot_prediction_on_map(
        search_lat=search_lat,
        search_lng=search_lng,
        target_lat=test_sample['target_latitude'],
        target_lng=test_sample['target_longitude'],
        pred_box=pred_box,
        title="Example Prediction - Munich",
        save_path=figures_dir / "example_prediction.png"
    )
    
    print(f"\n✓ Visualizations generated in {figures_dir}")
    
    # Final summary
    print_section("PIPELINE COMPLETE!")
    print("Generated files:")
    print(f"  • Data: {output_dir}")
    print(f"  • Model: {save_path}")
    print(f"  • Results: {results_path}")
    print(f"  • Figures: {figures_dir}")
    print("\nNext steps:")
    print("  • Review evaluation results")
    print("  • Explore visualizations")
    print("  • Run tests: pytest tests/ -v")
    print("  • Open marimo notebook: marimo edit notebooks/exploratory/01_data_exploration.py")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()

