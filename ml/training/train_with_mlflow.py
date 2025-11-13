"""
Training script with MLflow integration.

Trains PyTorch Lightning model and logs experiments to MLflow.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional

import mlflow.pytorch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger

import mlflow

# Add ml package to path
ml_path = Path(__file__).parents[1]
sys.path.insert(0, str(ml_path))

from data.dataset import create_dataloaders  # noqa: E402
from models.location_model import LocationRetrievalModel  # noqa: E402


def train_model(
    train_path: str,
    val_path: str,
    test_path: Optional[str] = None,
    mlflow_tracking_uri: str = "http://localhost:5000",
    experiment_name: str = "location_retrieval",
    run_name: Optional[str] = None,
    n_continuous: int = 11,
    n_categorical: int = 3,
    embedding_dim: int = 64,
    hidden_dim: int = 256,
    dropout_rate: float = 0.5,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 10,
    num_workers: int = 4,
    accelerator: str = "auto",
    devices: int = 1,
    log_every_n_steps: int = 10,
    checkpoint_dir: Optional[str] = None,
) -> pl.LightningModule:
    """
    Train location retrieval model with MLflow tracking.

    Args:
        train_path: Path to training Parquet file
        val_path: Path to validation Parquet file
        test_path: Path to test Parquet file (optional)
        mlflow_tracking_uri: MLflow tracking server URI
        experiment_name: MLflow experiment name
        run_name: MLflow run name (optional)
        n_continuous: Number of continuous features
        n_categorical: Number of categorical features
        embedding_dim: Embedding dimension
        hidden_dim: Hidden layer dimension
        dropout_rate: Dropout rate
        learning_rate: Learning rate
        weight_decay: Weight decay
        batch_size: Batch size
        max_epochs: Maximum number of epochs
        patience: Early stopping patience
        num_workers: Number of dataloader workers
        accelerator: PyTorch Lightning accelerator
        devices: Number of devices
        log_every_n_steps: Logging frequency
        checkpoint_dir: Directory for model checkpoints

    Returns:
        Trained model
    """
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(mlflow_tracking_uri)  # type: ignore[attr-defined]
    mlflow.set_experiment(experiment_name)  # type: ignore[attr-defined]

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    if test_loader:
        print(f"Test samples: {len(test_loader.dataset)}")

    # Create model
    print("\nInitializing model...")
    model = LocationRetrievalModel(
        n_continuous=n_continuous,
        n_categorical=n_categorical,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    # MLflow logger
    mlflow_logger = MLFlowLogger(
        experiment_name=experiment_name,
        tracking_uri=mlflow_tracking_uri,
        run_name=run_name,
    )

    # Log hyperparameters
    mlflow_logger.log_hyperparams(
        {
            "n_continuous": n_continuous,
            "n_categorical": n_categorical,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "dropout_rate": dropout_rate,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
        }
    )

    # Callbacks
    callbacks = []

    # Early stopping
    early_stop_callback = EarlyStopping(
        monitor="val/loss",
        min_delta=0.0001,
        patience=patience,
        verbose=True,
        mode="min",
    )
    callbacks.append(early_stop_callback)

    # Model checkpoint
    if checkpoint_dir is None:
        checkpoint_dir = "./checkpoints"

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="location_model-{epoch:02d}-{val/loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    callbacks.append(checkpoint_callback)

    # Trainer
    print("\nInitializing trainer...")
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices,
        logger=mlflow_logger,
        callbacks=callbacks,
        log_every_n_steps=log_every_n_steps,
        deterministic=True,
        enable_progress_bar=True,
    )

    # Start MLflow run
    with mlflow.start_run(run_name=run_name):  # type: ignore[attr-defined]
        # Train
        print("\nStarting training...")
        trainer.fit(model, train_loader, val_loader)

        # Test
        if test_loader:
            print("\nRunning test evaluation...")
            trainer.test(model, test_loader)

        # Log best model
        best_model_path = checkpoint_callback.best_model_path
        print(f"\nBest model saved at: {best_model_path}")

        # Log model to MLflow
        mlflow.pytorch.log_model(
            model,
            "model",
            registered_model_name="LocationRetrievalModel",
        )

        # Log best metrics
        mlflow.log_metric(  # type: ignore[attr-defined]
            "best_val_loss", checkpoint_callback.best_model_score.item()
        )

        print("\n✓ Training complete!")
        print(f"MLflow run ID: {mlflow_logger.run_id}")
        print(f"MLflow tracking URI: {mlflow_tracking_uri}")

    return model


def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(description="Train location retrieval model")

    # Data arguments
    parser.add_argument("--train-path", required=True, help="Path to training Parquet file")
    parser.add_argument("--val-path", required=True, help="Path to validation Parquet file")
    parser.add_argument("--test-path", help="Path to test Parquet file")

    # MLflow arguments
    parser.add_argument(
        "--mlflow-tracking-uri",
        default="http://localhost:5000",
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--experiment-name",
        default="location_retrieval",
        help="MLflow experiment name",
    )
    parser.add_argument("--run-name", help="MLflow run name")

    # Model arguments
    parser.add_argument(
        "--n-continuous", type=int, default=11, help="Number of continuous features"
    )
    parser.add_argument(
        "--n-categorical", type=int, default=3, help="Number of categorical features"
    )
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--dropout-rate", type=float, default=0.5, help="Dropout rate")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay")

    # Training arguments
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--max-epochs", type=int, default=100, help="Maximum epochs")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--accelerator", default="auto", help="Accelerator type")
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument("--checkpoint-dir", help="Checkpoint directory")

    args = parser.parse_args()

    # Train model
    train_model(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        n_continuous=args.n_continuous,
        n_categorical=args.n_categorical,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        accelerator=args.accelerator,
        devices=args.devices,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
