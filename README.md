# Intelligent Location Retrieval for Vacation Rentals

[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![MLX](https://img.shields.io/badge/MLX-0.29+-orange.svg)](https://github.com/ml-explore/mlx)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A proof-of-concept implementation of contextual multi-armed bandit system for vacation rental search, inspired by [Airbnb's evolution from heuristics to reinforcement learning](https://medium.com/airbnb-engineering/transforming-location-retrieval-at-airbnb-a-journey-from-heuristics-to-reinforcement-learning-d33ffc4ddb8f).

## Overview

This project demonstrates how machine learning and reinforcement learning techniques can dynamically determine relevant search areas for vacation rental queries. The system uses:

- **Supervised Learning**: Neural network baseline predicting map areas from search context
- **Monte Carlo Dropout**: Uncertainty estimation through multiple forward passes
- **Upper Confidence Bound (UCB)**: Exploration strategy balancing known patterns with discovery
- **Daily Retraining Loop**: Simulated contextual bandit learning from exploration feedback

## Key Features

- ✅ MLX framework implementation optimized for Apple Silicon
- ✅ Custom loss function (containment + area minimization + validity)
- ✅ MC Dropout for principled uncertainty quantification
- ✅ UCB exploration strategy with adaptive exploration factors
- ✅ Comprehensive evaluation metrics (recall, area efficiency, calibration)
- ✅ Interactive map visualizations
- ✅ Multi-cycle retraining simulation
- ✅ Full unit test coverage

## Project Structure

```
vacation_rentals/
├── data/
│   ├── raw/                    # Inside Airbnb data (Munich)
│   ├── interim/                # Processed features
│   └── processed/              # Train/val/test splits
├── src/
│   ├── data/                   # Data loading & feature engineering
│   ├── models/                 # MLX model, loss, MC Dropout, UCB
│   ├── training/               # Training pipeline & retraining
│   └── evaluation/             # Metrics & visualizations
├── tests/                      # Unit tests
├── scripts/                    # Utility scripts
├── notebooks/                  # Marimo notebooks (exploratory)
└── reports/                    # Results & figures
```

## Installation

### Requirements

- macOS with Apple Silicon (M1/M2/M3/M4) for MLX
- Python 3.9+

### Setup

```bash
# Clone repository
cd /Users/coltallen/Projects/vacation_rentals

# Install dependencies
pip install -r requirements.txt

# Install pre-commit hooks (recommended)
make precommit
# OR: pre-commit install

# Verify MLX installation
python -c "import mlx.core as mx; print('MLX version:', mx.__version__)"
```

## Quick Start

### 1. Generate Synthetic Dataset

```bash
python scripts/generate_dataset.py
```

This creates:

- `data/processed/munich_train.parquet` (~14,000 samples)
- `data/processed/munich_val.parquet` (~3,000 samples)
- `data/processed/munich_test.parquet` (~3,000 samples)

### 2. Train the Model

```bash
python src/training/train.py
```

Trains a 2-layer neural network (256 hidden units) with:

- Dropout (p=0.5) for MC Dropout
- Adam optimizer (lr=1e-4)
- Early stopping (patience=10)
- Custom loss (containment + area penalty + validity)

### 3. Evaluate Performance

```bash
python src/evaluation/metrics.py
```

Computes:

- **Booking recall**: % of listings contained in predicted areas
- **Area efficiency**: Mean/median area size
- **Uncertainty calibration**: Coverage at 1σ, 2σ, 3σ
- **Exploration behavior**: UCB expansion ratios

### 4. Simulate Daily Retraining

```bash
python src/training/daily_retrain.py
```

Runs 5 cycles of:

1. MC Dropout prediction (32 samples)
2. UCB exploration (k starts at 3.0, decreases to 1.5)
3. Simulate new bookings from explored areas
4. Retrain model (10 epochs per cycle)

### 5. Run Tests

```bash
pytest tests/ -v
```

### 6. Code Quality Checks

The project uses [pre-commit](https://pre-commit.com/) hooks for automated code quality:

```bash
# Run all pre-commit hooks manually
pre-commit run --all-files

# Or use make commands
make format  # Format code with black & isort
make lint    # Run flake8 & mypy checks
```

Hooks automatically run on `git commit` to ensure code quality.

## Technical Details

### Model Architecture

```python
LocationRetrievalModel(
    n_continuous=9,      # Search features
    n_categorical=19,    # Categorical embeddings
    embedding_dim=64,    # Embedding dimension
    hidden_dim=256,      # Hidden layer size
    dropout_rate=0.5     # For MC Dropout
)

# Input: Search query features
# Output: 4 floats [lat_offset_min, lng_offset_min, lat_offset_max, lng_offset_max]
```

### Features

**Continuous (9)**:

- `search_latitude`, `search_longitude`
- `num_guests`, `stay_length_days`
- `price_min`, `price_max`
- `season_cos`, `season_sin` (cyclical encoding)
- `location_type_encoded`

**Categorical (19)**:

- Property types, room types, amenities (top 15)

### Loss Function

```
L = w1 * containment_loss + w2 * area_penalty + w3 * validity_penalty

containment_loss = MSE(predicted_box, target_listing)
area_penalty = mean(box_width * box_height)
validity_penalty = penalty for invalid boxes (min > max)

Weights: w1=1.0, w2=0.1, w3=10.0
```

### Monte Carlo Dropout

```python
# Enable dropout during inference
mean_pred, std_pred = mc_dropout_predict(
    model, features, n_samples=32
)

# std_pred represents epistemic uncertainty
```

### UCB Exploration

```python
ucb_pred = mean_pred + k * std_pred

# k=3.0: High exploration (early cycles)
# k=1.5: Lower exploration (later cycles)
```

## Results

### Expected Performance (Munich Dataset)

| Metric | Target | Notes |
|--------|--------|-------|
| Booking Recall | >70% | Predicted areas contain booked listings |
| Mean Area | <50 km² | Compact, efficient retrieval areas |
| Calibration (1σ) | ~68% | Well-calibrated uncertainty |
| Exploration Ratio | 2-3x | Larger areas for uncertain locations |

### Visualizations

- `reports/figures/single_prediction.png`: Example prediction on Munich map
- `reports/figures/uncertainty_comparison.png`: Mean vs UCB predictions
- `reports/figures/training_history.png`: Loss curves
- `reports/figures/retraining_history.png`: Multi-cycle RL learning

## Data Source

This project uses [Inside Airbnb](https://insideairbnb.com/get-the-data/) data:

- **City**: Munich, Germany
- **Listings**: ~12,800 properties
- **Reviews**: ~226,700 (used as booking proxy)
- **License**: CC BY 4.0

## References

- [Airbnb Blog Post](https://medium.com/airbnb-engineering/transforming-location-retrieval-at-airbnb-a-journey-from-heuristics-to-reinforcement-learning-d33ffc4ddb8f)
- [Technical Paper](https://arxiv.org/pdf/2408.13399)
- [MLX Documentation](https://ml-explore.github.io/mlx/)
- [Inside Airbnb](https://insideairbnb.com/)

## Project Timeline

**Duration**: 1-2 weeks
**Status**: ✅ Complete

### Completed Components

- [x] Data loading and feature engineering
- [x] Synthetic search-booking dataset generation
- [x] MLX model with embeddings and dropout
- [x] Custom loss function
- [x] Training pipeline with early stopping
- [x] Monte Carlo Dropout implementation
- [x] UCB exploration strategy
- [x] Evaluation metrics (recall, area, calibration)
- [x] Map visualizations
- [x] Daily retraining simulation
- [x] Unit tests (6 test modules, 30+ tests)
- [x] Documentation

## Future Enhancements

- [ ] Multi-city comparison (Paris, Mallorca, Barcelona)
- [ ] Simple heuristic baseline for comparison
- [ ] Interactive dashboard with Streamlit/Gradio
- [ ] Ablation study: dropout vs no dropout
- [ ] Complex polygonal areas (vs rectangles)
- [ ] Real-time deployment with FastAPI

## License

MIT License - See LICENSE file for details

## Acknowledgments

Inspired by the excellent work of the Airbnb Search team on location retrieval optimization. This is an educational project for demonstrating contextual bandit and uncertainty-aware ML techniques.

## Contact

For questions or suggestions, please open an issue on GitHub.

---

**Built with ❤️ using MLX and Python**
