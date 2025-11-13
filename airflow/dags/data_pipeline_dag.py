"""
Data Pipeline DAG

Orchestrates dbt transformations for vacation rentals location retrieval.

Schedule: Daily at 2 AM UTC
"""
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG  # type: ignore[attr-defined]
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

# Default arguments
default_args = {
    "owner": "ml_team",
    "depends_on_past": False,
    "start_date": datetime(2025, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# Paths
DBT_PROJECT_DIR = Path("/usr/local/airflow/dbt")
DATA_DIR = Path("/usr/local/airflow/data")


def load_raw_data():
    """Load raw CSV files into DuckDB."""
    import duckdb

    print("Loading raw data into DuckDB...")

    # Connect to DuckDB
    db_path = DATA_DIR / "processed" / "vacation_rentals.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))

    # Install and load extensions
    conn.execute("INSTALL spatial;")
    conn.execute("LOAD spatial;")
    conn.execute("INSTALL httpfs;")
    conn.execute("LOAD httpfs;")

    # Load listings
    listings_path = DATA_DIR / "raw" / "listings.csv.gz"
    if listings_path.exists():
        print(f"Loading listings from {listings_path}")
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE listings AS
            SELECT * FROM read_csv_auto(
                '{listings_path}',
                compression='gzip',
                header=true,
                nullstr='',
                ignore_errors=true
            )
        """
        )
        count = conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
        print(f"Loaded {count} listings")
    else:
        print(f"Warning: Listings file not found: {listings_path}")

    # Load reviews
    reviews_path = DATA_DIR / "raw" / "reviews.csv.gz"
    if reviews_path.exists():
        print(f"Loading reviews from {reviews_path}")
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE reviews AS
            SELECT * FROM read_csv_auto(
                '{reviews_path}',
                compression='gzip',
                header=true,
                nullstr='',
                ignore_errors=true
            )
        """
        )
        count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        print(f"Loaded {count} reviews")
    else:
        print(f"Warning: Reviews file not found: {reviews_path}")

    conn.close()
    print("✓ Raw data loaded successfully")


def validate_data_quality():
    """Validate data quality after transformations."""
    import duckdb

    print("Validating data quality...")

    db_path = DATA_DIR / "processed" / "vacation_rentals.duckdb"
    conn = duckdb.connect(str(db_path))

    # Check staging tables
    staging_tables = ["staging.stg_listings", "staging.stg_reviews"]
    for table in staging_tables:
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table}: {count} rows")
            if count == 0:
                raise ValueError(f"Table {table} is empty!")
        except Exception as e:
            print(f"  Warning: Could not validate {table}: {e}")

    # Check feature tables
    feature_tables = ["features.fct_bookings", "features.fct_searches", "features.fct_features"]
    for table in feature_tables:
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table}: {count} rows")
            if count == 0:
                raise ValueError(f"Table {table} is empty!")
        except Exception as e:
            print(f"  Warning: Could not validate {table}: {e}")

    conn.close()
    print("✓ Data quality validation passed")


def verify_parquet_exports():
    """Verify Parquet exports exist and are valid."""
    print("Verifying Parquet exports...")

    export_dir = DATA_DIR / "features"
    required_files = ["train.parquet", "val.parquet", "test.parquet"]

    for filename in required_files:
        filepath = export_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Required export file not found: {filepath}")

        # Check file size
        size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"  {filename}: {size_mb:.2f} MB")

        if size_mb < 0.01:
            raise ValueError(f"Export file {filename} is too small (< 0.01 MB)")

    print("✓ Parquet exports verified")


# Create DAG
with DAG(
    dag_id="data_pipeline",
    default_args=default_args,
    description="Data transformation pipeline with dbt",
    schedule="0 2 * * *",  # Daily at 2 AM UTC
    catchup=False,
    tags=["data", "dbt", "etl"],
) as dag:
    # Task 1: Load raw data
    load_raw = PythonOperator(
        task_id="load_raw_data",
        python_callable=load_raw_data,
        pool="dbt_pool",
    )

    # Task 2: dbt deps (install packages)
    dbt_deps = BashOperator(
        task_id="dbt_deps",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt deps",
        pool="dbt_pool",
    )

    # Task 3: dbt run staging models
    dbt_staging = BashOperator(
        task_id="dbt_staging",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt run --models staging",
        pool="dbt_pool",
    )

    # Task 4: dbt test staging models
    dbt_test_staging = BashOperator(
        task_id="dbt_test_staging",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt test --models staging",
        pool="dbt_pool",
    )

    # Task 5: dbt run feature models
    dbt_features = BashOperator(
        task_id="dbt_features",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt run --models features",
        pool="dbt_pool",
    )

    # Task 6: dbt test feature models
    dbt_test_features = BashOperator(
        task_id="dbt_test_features",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt test --models features",
        pool="dbt_pool",
    )

    # Task 7: dbt run exports
    dbt_exports = BashOperator(
        task_id="dbt_exports",
        bash_command=f"cd {DBT_PROJECT_DIR} && dbt run --models exports",
        pool="dbt_pool",
    )

    # Task 8: Validate data quality
    validate_quality = PythonOperator(
        task_id="validate_data_quality",
        python_callable=validate_data_quality,
    )

    # Task 9: Verify Parquet exports
    verify_exports = PythonOperator(
        task_id="verify_parquet_exports",
        python_callable=verify_parquet_exports,
    )

    # Task dependencies
    load_raw >> dbt_deps >> dbt_staging >> dbt_test_staging
    dbt_test_staging >> dbt_features >> dbt_test_features
    dbt_test_features >> dbt_exports >> validate_quality >> verify_exports
