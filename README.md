# Vacation Rentals Data Science Project

A well-structured data science project promoting reproducibility, collaboration, and maintainability.

## Project Structure

```
.
├── data/
│   ├── raw/          # Original, immutable data
│   ├── interim/      # Intermediate data transformations
│   └── processed/    # Final, canonical datasets for modeling
├── notebooks/
│   ├── exploratory/  # Exploratory data analysis notebooks
│   └── reports/      # Final analysis and reporting notebooks
├── src/
│   ├── features/     # Feature engineering scripts
│   ├── models/       # Model training and evaluation scripts
│   └── visualization/ # Visualization utilities
├── reports/
│   ├── figures/      # Generated figures and plots
│   └── html/         # HTML reports
├── tests/            # Unit tests for source code
├── requirements.txt  # Python dependencies
└── setup.py         # Package installation script
```

## Getting Started

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd vacation_rentals
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install -e .
```

## Usage

### Running Exploratory Analysis

Notebooks in `notebooks/exploratory/` contain exploratory data analysis.

### Feature Engineering

Feature engineering scripts are located in `src/features/`.

### Model Training

Model training scripts are in `src/models/`.

### Running Tests

```bash
pytest tests/
```

## Data

- **Raw data**: Place original, unprocessed data files in `data/raw/`
- **Interim data**: Intermediate transformations go in `data/interim/`
- **Processed data**: Final datasets for modeling in `data/processed/`

## Contributing

1. Create a feature branch
2. Make your changes
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

[Add your license here]

## Authors

[Add author information here]

