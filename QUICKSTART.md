# Quick Start Guide

Get up and running with the Vacation Rentals ML Pipeline in **15 minutes**.

## Prerequisites

- **Python 3.10+**
- **Docker Desktop** (running)
- **8GB+ RAM**
- **10GB+ free disk space**

## Step-by-Step Setup

### 1. Install Astro CLI

```bash
# macOS
brew install astro

# Or via pip
pip install astro-cli

# Verify installation
astro version
```

### 2. Clone and Navigate

```bash
cd /Users/coltallen/Projects/vacation_rentals
```

### 3. Start Services

```bash
# Start Airflow + MLflow
astro dev start

# This will:
# - Build Docker images
# - Start Airflow (webserver, scheduler, database)
# - Start MLflow tracking server
# - Mount your code as volumes
```

Wait for services to be ready (~2-3 minutes on first run).

### 4. Access UIs

Open in your browser:

- **Airflow**: <http://localhost:8080>
  - Username: `admin`
  - Password: `admin`

- **MLflow**: <http://localhost:5000>

### 5. Prepare Data

```bash
# If you have Inside Airbnb data:
# 1. Download listings.csv.gz and reviews.csv.gz
# 2. Place them in data/raw/

# For Munich:
cd data/raw
wget http://data.insideairbnb.com/germany/bv/munich/2024-09-24/data/listings.csv.gz
wget http://data.insideairbnb.com/germany/bv/munich/2024-09-24/data/reviews.csv.gz
```

### 6. Run Data Pipeline

In Airflow UI (<http://localhost:8080>):

1. Navigate to **DAGs**
2. Find `data_pipeline`
3. Click the **▶️ Play** button to trigger it
4. Monitor progress in **Graph** view

Or via CLI:

```bash
astro dev run dags trigger data_pipeline
```

Wait for completion (~5-10 minutes depending on data size).

### 7. Run Training Pipeline

In Airflow UI:

1. Find `ml_training_pipeline`
2. Trigger it

Or via CLI:

```bash
astro dev run dags trigger ml_training_pipeline
```

Wait for completion (~10-20 minutes for training).

### 8. View Results

#### MLflow UI

1. Go to <http://localhost:5000>
2. Click **Experiments** → `location_retrieval`
3. View metrics, parameters, and artifacts
4. Check **Models** for registered model

#### Airflow Logs

1. Go to <http://localhost:8080>
2. Click on DAG → Task → Logs
3. See detailed execution logs

### 9. Explore RL Demo

```bash
# Install Jupyter
pip install jupyter

# Start notebook
cd notebooks
jupyter notebook rl_demonstration.ipynb
```

Follow the notebook to see:

- Monte Carlo Dropout in action
- UCB exploration strategy
- Visualization of uncertainty

## What's Next?

### Development Workflow

```bash
# Make changes to code
vim ml/models/location_model.py

# Restart Airflow (if needed)
astro dev restart

# View logs
astro dev logs

# Stop services
astro dev stop

# Start again
astro dev start
```

### Run dbt Directly

```bash
# Enter Airflow container
astro dev bash

# Inside container:
cd /usr/local/airflow/dbt
dbt run --models staging
dbt test
dbt docs generate
dbt docs serve
```

### Test PyTorch Model Locally

```bash
# Outside container:
python ml/models/location_model.py
python ml/models/mc_dropout.py
python ml/models/ucb_exploration.py
```

### Trigger Training with Custom Parameters

```python
# Python API
from ml.training.train_with_mlflow import train_model

model = train_model(
    train_path="data/features/train.parquet",
    val_path="data/features/val.parquet",
    max_epochs=50,
    batch_size=64,
    learning_rate=1e-3,
)
```

## Troubleshooting

### Services won't start

```bash
# Check Docker is running
docker ps

# Reset Astro
astro dev kill
astro dev start
```

### DAG not showing up

```bash
# Refresh DAGs
astro dev run dags list-import-errors

# Check logs
astro dev logs --scheduler
```

### Out of memory

```bash
# In docker-compose.override.yml, reduce:
# - Airflow workers
# - MLflow memory limits
# - PyTorch batch size
```

### dbt errors

```bash
# Check DuckDB connection
astro dev bash
cd /usr/local/airflow/dbt
dbt debug
```

### Model not found in MLflow

```bash
# Check MLflow is running
curl http://localhost:5000/health

# Check experiments
curl http://localhost:5000/api/2.0/mlflow/experiments/list
```

## Common Commands

```bash
# Astro CLI
astro dev start          # Start all services
astro dev stop           # Stop all services
astro dev restart        # Restart services
astro dev kill           # Kill and remove containers
astro dev bash           # Enter Airflow container
astro dev logs           # View logs
astro dev pytest         # Run tests

# Airflow
astro dev run dags list                      # List DAGs
astro dev run dags trigger data_pipeline     # Trigger DAG
astro dev run dags test data_pipeline        # Test DAG
astro dev run tasks test <dag_id> <task_id>  # Test task

# dbt (inside container)
dbt run                  # Run all models
dbt test                 # Run all tests
dbt docs generate        # Generate documentation
dbt docs serve           # Serve documentation
```

## Next Steps

1. **Read the Architecture**: See `MIGRATION_PLAN.md`
2. **Explore Code**: Browse `ml/`, `dbt/`, `airflow/dags/`
3. **Modify Models**: Edit dbt SQL or PyTorch code
4. **Add Tests**: Create new tests in `ml/tests/`
5. **Customize DAGs**: Adjust schedules and parameters
6. **Deploy**: Follow `README_NEW_ARCHITECTURE.md` for deployment

## Support

- **Documentation**: `docs/` folder
- **Examples**: `notebooks/` folder
- **Issues**: GitHub Issues
- **Community**: Airflow Slack, dbt Slack

---

## Enjoy Building

Enjoy building with Airflow + dbt + PyTorch + MLflow! 🚀
