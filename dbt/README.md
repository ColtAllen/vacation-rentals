# dbt Project: Vacation Rentals

Data transformation pipeline for vacation rentals location retrieval ML system.

## Project Structure

```text
dbt/
├── models/
│   ├── staging/           # Clean raw data
│   │   ├── stg_listings.sql
│   │   └── stg_reviews.sql
│   ├── features/          # Feature engineering
│   │   ├── fct_bookings.sql
│   │   ├── fct_searches.sql
│   │   └── fct_features.sql
│   └── exports/           # Parquet exports
│       ├── exp_train.sql
│       ├── exp_val.sql
│       └── exp_test.sql
├── macros/                # Custom macros
│   └── load_raw_data.sql
├── tests/                 # Data tests
├── dbt_project.yml        # Project config
└── profiles.yml           # DuckDB connection
```

## Data Flow

```text
Raw CSV (.gz)
    ↓
[macros/load_raw_data]
    ↓
DuckDB Tables
    ↓
[models/staging]
    ↓
Clean Views
    ↓
[models/features]
    ↓
Feature Tables
    ↓
[models/exports]
    ↓
Parquet Files
```

## Commands

### Setup

```bash
# Install dbt packages
dbt deps

# Test connection
dbt debug
```

### Load Raw Data

```bash
# From DuckDB CLI or Python
dbt run-operation load_raw_listings --args '{csv_path: /data/raw/listings.csv.gz}'
dbt run-operation load_raw_reviews --args '{csv_path: /data/raw/reviews.csv.gz}'
```

### Run Models

```bash
# Run all models
dbt run

# Run specific models
dbt run --models staging
dbt run --models features
dbt run --models exports

# Run with tags
dbt run --select tag:staging
dbt run --select tag:exports
```

### Test Data Quality

```bash
# Run all tests
dbt test

# Test specific models
dbt test --models stg_listings
dbt test --models fct_features
```

### Generate Documentation

```bash
# Generate docs
dbt docs generate

# Serve docs locally
dbt docs serve --port 8081
```

## Model Descriptions

### Staging Models

#### `stg_listings`

- **Purpose**: Clean and standardize raw listings
- **Materialization**: View
- **Key Transformations**:
  - Parse price ($XX,XXX → numeric)
  - Validate coordinates (Munich bounds)
  - Create geometry points
  - Filter by minimum reviews

#### `stg_reviews`

- **Purpose**: Clean and standardize raw reviews
- **Materialization**: View
- **Key Transformations**:
  - Parse dates
  - Extract temporal features
  - Filter recent reviews (2020+)

### Feature Models

#### `fct_bookings`

- **Purpose**: Generate synthetic booking events
- **Materialization**: Table
- **Logic**: Each review = 1 booking

#### `fct_searches`

- **Purpose**: Generate synthetic search queries
- **Materialization**: Table
- **Logic**: Add spatial noise to booking location

#### `fct_features`

- **Purpose**: Engineer all ML features
- **Materialization**: Table
- **Features**:
  - Temporal: year, month, day_of_week, is_weekend, is_summer
  - Spatial: lat, lon, distance
  - Categorical: room_type, property_type, neighborhood
  - Aggregates: neighborhood statistics
  - Split: train/val/test (70/15/15)

### Export Models

#### `exp_train`, `exp_val`, `exp_test`

- **Purpose**: Export to Parquet for PyTorch
- **Materialization**: External (Parquet files)
- **Location**: `/data/features/{split}.parquet`

## Tests

### Source Tests

- `unique` and `not_null` on primary keys
- Coordinate validation

### Staging Tests

- Price range validation
- Relationship tests (reviews → listings)

### Feature Tests

- Split value validation
- Distance range validation

## Variables

Configurable in `dbt_project.yml`:

```yaml
vars:
  city: 'Munich'
  min_reviews: 5
  search_radius_km: 10
  embedding_dims:
    neighborhood: 8
    room_type: 4
    property_type: 8
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
```

## DuckDB Extensions

Required extensions (auto-installed):

- `spatial` - Geospatial functions
- `httpfs` - HTTP file system
- `parquet` - Parquet I/O

## Integration with Airflow

Models are orchestrated via `airflow/dags/data_pipeline_dag.py`:

```python
# Airflow DAG structure
load_raw_data >> dbt_staging >> dbt_features >> dbt_exports
```

## Performance Tips

1. **Incremental Models**: Can be added for large datasets
2. **Indexes**: DuckDB automatically optimizes
3. **Partitioning**: Parquet exports are split by `split` column
4. **Memory**: Configure in `profiles.yml` (default: 4GB)

## Troubleshooting

### "Table does not exist"

Run `load_raw_data` macros first

### "Extension not found"

Install DuckDB extensions: `duckdb -c "INSTALL spatial; LOAD spatial;"`

### "Out of memory"

Increase `memory_limit` in `profiles.yml`

---

**Maintained by**: ML Engineering Team
**Last Updated**: 2025-11-13
