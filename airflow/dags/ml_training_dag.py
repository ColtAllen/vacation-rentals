"""
ML Training Pipeline DAG

Trains PyTorch Lightning model with MLflow tracking.

Schedule: Daily at 4 AM UTC (after data pipeline)
"""
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG  # type: ignore[attr-defined]
from airflow.operators.python import PythonOperator
from airflow.sensors.external_task import ExternalTaskSensor

# Default arguments
default_args = {
    "owner": "ml_team",
    "depends_on_past": False,
    "start_date": datetime(2025, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

# Paths
DATA_DIR = Path("/usr/local/airflow/data")
ML_DIR = Path("/usr/local/airflow/ml")
CHECKPOINT_DIR = Path("/usr/local/airflow/checkpoints")


def train_model(**context):
    """Train location retrieval model with MLflow."""
    import sys

    sys.path.insert(0, str(ML_DIR))

    from training.train_with_mlflow import train_model

    # Get variables from Airflow
    mlflow_uri = context["var"]["value"].get("mlflow_tracking_uri", "http://mlflow:5000")

    # Training configuration
    train_path = str(DATA_DIR / "features" / "train.parquet")
    val_path = str(DATA_DIR / "features" / "val.parquet")
    test_path = str(DATA_DIR / "features" / "test.parquet")

    print("Training with data from:")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")
    print(f"  Test: {test_path}")

    # Get execution date for run name
    execution_date = context["execution_date"].strftime("%Y-%m-%d")
    run_name = f"training_{execution_date}"

    # Train model
    train_model(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        mlflow_tracking_uri=mlflow_uri,
        experiment_name="location_retrieval",
        run_name=run_name,
        n_continuous=11,
        n_categorical=3,
        embedding_dim=64,
        hidden_dim=256,
        dropout_rate=0.5,
        learning_rate=1e-3,
        weight_decay=1e-5,
        batch_size=32,
        max_epochs=50,
        patience=10,
        num_workers=2,
        accelerator="cpu",
        devices=1,
        checkpoint_dir=str(CHECKPOINT_DIR),
    )

    print("✓ Training completed successfully")

    # Push metrics to XCom
    return {
        "run_name": run_name,
        "model_registered": True,
    }


def evaluate_model(**context):
    """Evaluate trained model on test set."""
    import sys

    sys.path.insert(0, str(ML_DIR))

    import torch
    from data.dataset import create_dataloaders

    import mlflow

    mlflow_uri = context["var"]["value"].get("mlflow_tracking_uri", "http://mlflow:5000")
    mlflow.set_tracking_uri(mlflow_uri)

    print("Loading latest model from MLflow...")

    # Load model
    model_name = "LocationRetrievalModel"
    model_version = "latest"
    model_uri = f"models:/{model_name}/{model_version}"

    try:
        model = mlflow.pytorch.load_model(model_uri)
        print(f"✓ Loaded model: {model_uri}")
    except Exception as e:
        print(f"Could not load model from registry: {e}")
        print("This is expected on first run. Skipping evaluation.")
        return {"evaluation_skipped": True}

    # Load test data
    test_path = str(DATA_DIR / "features" / "test.parquet")
    _, _, test_loader = create_dataloaders(
        train_path=str(DATA_DIR / "features" / "train.parquet"),
        val_path=str(DATA_DIR / "features" / "val.parquet"),
        test_path=test_path,
        batch_size=32,
        num_workers=2,
    )

    # Compute test metrics
    model.eval()
    test_losses = []

    with torch.no_grad():
        for batch in test_loader:
            continuous = batch["continuous"]
            categorical = batch["categorical"]
            targets = batch["targets"]
            search_coords = batch["search_coords"]

            predictions = model(continuous, categorical)
            loss, _ = model.compute_loss(predictions, targets, search_coords)
            test_losses.append(loss.item())

    avg_test_loss = sum(test_losses) / len(test_losses)
    print(f"Test loss: {avg_test_loss:.4f}")

    # Log to MLflow
    with mlflow.start_run():
        mlflow.log_metric("test_loss", avg_test_loss)

    return {
        "test_loss": avg_test_loss,
        "evaluation_complete": True,
    }


def check_model_performance(**context):
    """Check if model performance is acceptable."""
    # Pull previous task results
    ti = context["ti"]
    eval_results = ti.xcom_pull(task_ids="evaluate_model")

    if eval_results.get("evaluation_skipped"):
        print("Evaluation was skipped (first run)")
        return

    test_loss = eval_results.get("test_loss")

    # Define threshold
    threshold = 1.0  # Adjust based on your requirements

    if test_loss > threshold:
        print(f"⚠️  Warning: Test loss ({test_loss:.4f}) exceeds threshold ({threshold})")
    else:
        print(f"✓ Model performance acceptable (test loss: {test_loss:.4f})")


# Create DAG
with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    description="ML training pipeline with PyTorch Lightning and MLflow",
    schedule="0 4 * * *",  # Daily at 4 AM UTC
    catchup=False,
    tags=["ml", "training", "pytorch", "mlflow"],
) as dag:
    # Sensor: Wait for data pipeline to complete
    wait_for_data = ExternalTaskSensor(
        task_id="wait_for_data_pipeline",
        external_dag_id="data_pipeline",
        external_task_id="verify_parquet_exports",
        allowed_states=["success"],
        failed_states=["failed", "skipped"],
        mode="poke",
        timeout=7200,  # 2 hours
        poke_interval=300,  # 5 minutes
    )

    # Task 1: Train model
    train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
        provide_context=True,
        pool="ml_pool",
    )

    # Task 2: Evaluate model
    evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
        provide_context=True,
    )

    # Task 3: Check performance
    check_performance = PythonOperator(
        task_id="check_model_performance",
        python_callable=check_model_performance,
        provide_context=True,
    )

    # Task dependencies
    wait_for_data >> train >> evaluate >> check_performance
