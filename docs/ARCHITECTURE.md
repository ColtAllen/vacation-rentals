# Architecture Documentation

## System Overview

The Vacation Rentals ML Pipeline is an end-to-end machine learning system for location
retrieval using contextual multi-armed bandits.

## Architecture Diagram

```text
┌─────────────────────────────────────────────────────────────┐
│                     User Interface                          │
│              (Airflow UI + MLflow UI)                       │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                Apache Airflow (Orchestration)               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Scheduler   │  │  Webserver   │  │  Workers     │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
          │                 │                 │
          ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│     dbt      │  │   PyTorch    │  │   MLflow     │
│  (Transform) │  │  Lightning   │  │  (Tracking)  │
└──────────────┘  └──────────────┘  └──────────────┘
          │                 │                 │
          └─────────────────┴─────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────┐
          │    DuckDB + Parquet Storage     │
          │  (Data, Features, Artifacts)    │
          └─────────────────────────────────┘
```

## Component Architecture

### 1. Orchestration Layer (Airflow)

**Purpose**: Workflow orchestration and scheduling

**Components**:

- **Scheduler**: Triggers DAGs on schedule
- **Webserver**: UI for monitoring and management
- **Workers**: Execute tasks
- **Database**: Metadata storage (SQLite for dev, Postgres for prod)

**DAGs**:

1. `data_pipeline`: ETL with dbt
2. `ml_training_pipeline`: Model training with PyTorch + MLflow

**Technology**: Apache Airflow 2.8 via Astro CLI

### 2. Data Transformation Layer (dbt)

**Purpose**: SQL-based data transformations

**Models**:

```text
staging/        # Clean raw data
├── stg_listings.sql
└── stg_reviews.sql

features/       # Feature engineering
├── fct_bookings.sql
├── fct_searches.sql
└── fct_features.sql

exports/        # Parquet exports for ML
├── exp_train.sql
├── exp_val.sql
└── exp_test.sql
```

**Flow**:

```text
Raw CSV → DuckDB Tables → dbt Staging → dbt Features → Parquet Files
```

**Technology**: dbt 1.7 with dbt-duckdb adapter

### 3. ML Training Layer (PyTorch Lightning)

**Purpose**: Deep learning model training

**Architecture**:

```python
LocationRetrievalModel(LightningModule)
├── Embeddings: Categorical features (dim=64)
├── FC1: Linear(input_dim, 256)
├── Dropout1: p=0.5
├── FC2: Linear(256, 256)
├── Dropout2: p=0.5
└── Output: Linear(256, 4)  # [lat_min, lng_min, lat_max, lng_max]
```

**Loss Function**:

```text
Total Loss = λ₁·Containment + λ₂·Area + λ₃·Validity

Containment: Ensures target within predicted box
Area: Penalizes overly large boxes
Validity: Ensures min < max coordinates
```

**Training Loop**:

1. Load Parquet data → PyTorch DataLoader
2. Train with Adam optimizer
3. Early stopping on validation loss
4. Checkpoint best models
5. Log to MLflow

**Technology**: PyTorch 2.1, PyTorch Lightning 2.1

### 4. Experiment Tracking Layer (MLflow)

**Purpose**: ML lifecycle management

**Features**:

- **Tracking**: Metrics, parameters, artifacts
- **Registry**: Model versioning and staging
- **Backend**: DuckDB for metadata
- **Artifacts**: Local filesystem

**Integration**:

```python
with mlflow.start_run():
    mlflow.log_params(hyperparameters)
    mlflow.log_metrics(train_metrics)
    mlflow.pytorch.log_model(model)
```

**Technology**: MLflow 2.10

### 5. Storage Layer (DuckDB + Parquet)

**Purpose**: Efficient data storage and querying

**Databases**:

```text
data/processed/
├── vacation_rentals.duckdb    # Main database
└── features.duckdb            # Features database

data/features/
├── train.parquet              # Training set
├── val.parquet                # Validation set
└── test.parquet               # Test set
```

**Schema**:

```sql
-- Staging
staging.stg_listings (listing_id, latitude, longitude, ...)
staging.stg_reviews (listing_id, reviewer_id, review_date, ...)

-- Features
features.fct_bookings (booking_id, listing_id, user_id, ...)
features.fct_searches (search_id, search_lat, search_lng, ...)
features.fct_features (search_id, ..., target_lat, target_lon)
```

**Technology**: DuckDB 1.0, Parquet

## Data Flow

### End-to-End Pipeline

```text
1. Raw Data Ingestion
   ├── Inside Airbnb CSV.gz files
   └── Load into DuckDB

2. dbt Staging
   ├── Clean listings data
   ├── Clean reviews data
   └── Validate with tests

3. dbt Feature Engineering
   ├── Generate bookings from reviews
   ├── Synthesize search queries
   ├── Compute features
   └── Train/val/test split

4. dbt Exports
   ├── Export to Parquet
   └── Optimized for PyTorch

5. ML Training
   ├── Load Parquet into PyTorch
   ├── Train Lightning model
   ├── Track with MLflow
   └── Register best model

6. Inference (RL Loop)
   ├── Load model from MLflow
   ├── MC Dropout predictions
   ├── UCB exploration
   └── Serve to users
```

### Data Volumes

| Stage | Rows | Size | Format |
|-------|------|------|--------|
| Raw Listings | ~20K | ~10MB | CSV.gz |
| Raw Reviews | ~200K | ~50MB | CSV.gz |
| Staging | ~20K + ~200K | ~100MB | DuckDB |
| Features | ~200K | ~80MB | DuckDB |
| Parquet Exports | ~200K | ~50MB | Parquet |

## ML Model Architecture

### Input Features

**Continuous (11)**:

- search_latitude, search_longitude
- search_year, search_month, search_dayofweek
- is_weekend, is_summer
- price_per_night
- neighborhood_listing_count
- neighborhood_avg_price, neighborhood_median_price

**Categorical (3)**:

- preferred_room_type
- preferred_property_type
- booked_neighborhood

### Output

4 floating-point values:

- `lat_offset_min`: Minimum latitude offset from search center
- `lng_offset_min`: Minimum longitude offset from search center
- `lat_offset_max`: Maximum latitude offset from search center
- `lng_offset_max`: Maximum longitude offset from search center

### Reinforcement Learning Components

**Monte Carlo Dropout**:

```python
predictor = MCDropoutPredictor(model, n_samples=32)
mean, std = predictor.predict(features)
```

**UCB Exploration**:

```python
ucb = UCBExploration(exploration_factor=2.0)
explored_pred = ucb.compute_ucb(mean, std)
```

**Strategy**:

- **Exploitation**: Use mean prediction (learned knowledge)
- **Exploration**: Add k·std to predictions (explore uncertain areas)
- **Balance**: Adjust k based on business needs

## Deployment Architecture

### Local Development

```text
Docker Compose:
├── Airflow (webserver, scheduler, db)
├── MLflow (tracking server)
└── Volumes (code, data, artifacts)
```

### Production (Future)

```text
Astronomer Cloud:
├── Airflow (managed service)
├── Worker pools (auto-scaling)
└── Environment management

AWS/GCP:
├── MLflow on EC2/Compute Engine
├── S3/GCS for artifacts
└── RDS/Cloud SQL for metadata

OR

Kubernetes:
├── Helm charts for Airflow
├── MLflow deployment
└── DuckDB on persistent volumes
```

## Security Considerations

### Current (Local Dev)

- ✅ No external network access
- ✅ Local Docker network isolation
- ✅ No secrets in code (variables in Airflow)

### Production Requirements

- 🔐 Secrets management (Vault, AWS Secrets Manager)
- 🔐 RBAC for Airflow and MLflow
- 🔐 Encrypted connections (TLS/SSL)
- 🔐 Data encryption at rest
- 🔐 Network policies and firewalls

## Scalability

### Current Capacity

- **Data**: Up to 1M searches/bookings
- **Training**: Single GPU/CPU
- **Inference**: 10-100 QPS

### Scaling Strategies

**Data**:

- DuckDB → PostgreSQL for concurrent writes
- Parquet partitioning by date
- Incremental dbt models

**Training**:

- Multi-GPU with Lightning
- Distributed data parallel
- Ray for hyperparameter tuning

**Inference**:

- Model serving (TorchServe, MLflow)
- Caching predictions
- Load balancing

## Monitoring and Observability

### Metrics to Track

**Data Pipeline**:

- Row counts at each stage
- dbt test failures
- Pipeline duration

**ML Training**:

- Training/validation loss
- Model size and inference time
- Data drift metrics

**RL System**:

- Exploration rate
- Uncertainty distribution
- User engagement (booking rate)

### Tools

- **Airflow**: Task logs, DAG runs, SLA alerts
- **MLflow**: Experiment metrics, model registry
- **dbt**: Test results, documentation
- **Custom**: Grafana dashboards (future)

## Cost Optimization

### Current Costs

- **Development**: $0 (local Docker)
- **Storage**: Negligible (< 1GB)

### Production Estimates

| Component | Monthly Cost (AWS) |
|-----------|-------------------|
| Airflow (Astronomer) | $300-1000 |
| MLflow (t3.medium) | $30-50 |
| Storage (S3) | $10-30 |
| **Total** | **$340-1080** |

### Optimization Tips

- Use spot instances for training
- Compress artifacts
- Prune old experiment runs
- Cache frequently accessed data

## Future Enhancements

### Short Term (1-3 months)

- [ ] Multi-city support
- [ ] A/B testing framework
- [ ] Real-time inference API
- [ ] Advanced monitoring dashboards

### Medium Term (3-6 months)

- [ ] Automated retraining on performance degradation
- [ ] Feature store integration
- [ ] Model ensembles
- [ ] Advanced RL algorithms (contextual Thompson sampling)

### Long Term (6-12 months)

- [ ] Multi-modal features (images, text)
- [ ] Personalization layers
- [ ] Real-time streaming features
- [ ] Global deployment

---

**Last Updated**: 2025-11-13
**Version**: 2.0.0
**Authors**: ML Engineering Team
