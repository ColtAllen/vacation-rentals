# Quickstart Guide

Get started with the Location Retrieval project in 5 minutes!

## Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.9 or higher
- Inside Airbnb data already in `data/raw/`

## Installation

```bash
# Navigate to project directory
cd /Users/coltallen/Projects/vacation_rentals

# Install dependencies
pip install -r requirements.txt

# Install pre-commit hooks (recommended for development)
make precommit

# Verify MLX installation
python -c "import mlx.core as mx; print('✓ MLX installed')"
```

## Run Complete Pipeline

### Option 1: One Command (Recommended)

```bash
make pipeline
```

This runs everything:

1. Generates synthetic dataset
2. Trains the model
3. Evaluates performance
4. Simulates daily retraining
5. Creates visualizations

### Option 2: Step by Step

```bash
# 1. Generate dataset
make data

# 2. Train model
make train

# 3. Evaluate
make evaluate

# 4. Simulate RL loop
make simulate
```

### Option 3: Python Scripts Directly

```bash
# Complete pipeline
python scripts/run_full_pipeline.py

# Or individual steps
python scripts/generate_dataset.py
python src/training/train.py
python src/evaluation/metrics.py
python src/training/daily_retrain.py
```

## Explore Results

### Check Outputs

```bash
# View model weights
ls -lh models/

# View evaluation results
cat models/evaluation_results.json | python -m json.tool

# View figures
open reports/figures/
```

### Run Interactive Notebook

```bash
make notebook
# Opens: notebooks/exploratory/01_data_exploration.py
```

### Run Tests

```bash
make test
# Runs all unit tests with coverage report
```

## Expected Results

### Training

- **Epochs**: ~30-50 (with early stopping)
- **Time**: ~5-10 minutes on M1/M2
- **Final Loss**: ~0.001-0.005

### Evaluation

- **Booking Recall**: >70%
- **Mean Area**: 10-50 km²
- **Calibration (1σ)**: ~65-70%

### Files Generated

```
data/processed/
├── munich_train.parquet    (~14,000 samples)
├── munich_val.parquet      (~3,000 samples)
└── munich_test.parquet     (~3,000 samples)

models/
├── location_retrieval_model.npz
├── training_history.json
├── evaluation_results.json
└── retraining_history.json

reports/figures/
├── training_history.png
├── retraining_history.png
└── example_prediction.png
```

## Troubleshooting

### Import Errors

```bash
# Make sure src is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### MLX Not Found

```bash
# Reinstall MLX
pip install --upgrade mlx
```

### Memory Issues

```bash
# Reduce batch size in src/training/train.py
# Change: batch_size=256 → batch_size=128
```

### Data Not Found

```bash
# Check data files exist
ls -lh data/raw/
# Should see: listings_munich.csv.gz, reviews_munich.csv.gz
```

## Customization

### Change City

```python
# In src/data/load_data.py, update paths:
data_path = Path(...) / "data" / "raw" / "listings_paris.csv.gz"
```

### Adjust Model Size

```python
# In src/models/location_model.py:
model = LocationRetrievalModel(
    hidden_dim=128,  # Smaller model
    dropout_rate=0.3  # Less regularization
)
```

### Tune Exploration

```python
# In src/models/ucb_exploration.py:
ucb = compute_ucb_area(mean, std, exploration_factor=3.0)  # More exploration
```

## Next Steps

1. **Analyze Results**: Review evaluation metrics and figures
2. **Experiment**: Try different hyperparameters
3. **Extend**: Add more cities or features
4. **Deploy**: Build API with FastAPI (future work)

## Quick Commands Reference

```bash
make help        # Show all commands
make install     # Install dependencies
make precommit   # Install pre-commit hooks
make format      # Format code (black + isort)
make lint        # Run linting checks
make data        # Generate dataset
make train       # Train model
make evaluate    # Evaluate model
make simulate    # Run RL simulation
make pipeline    # Run everything
make test        # Run tests
make notebook    # Open interactive notebook
make clean       # Clean generated files
```

## Getting Help

- Check `README.md` for detailed documentation
- Review `IMPLEMENTATION_SUMMARY.md` for technical details
- Run tests to verify everything works: `make test`
- Open an issue on GitHub for bugs

---

**Ready to go!** Run `make pipeline` to get started. 🚀
