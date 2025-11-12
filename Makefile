# Makefile for Vacation Rentals Location Retrieval Project

.PHONY: help install test clean data train evaluate visualize pipeline

help:
	@echo "Vacation Rentals Location Retrieval - Available Commands:"
	@echo ""
	@echo "  make install     - Install dependencies"
	@echo "  make test        - Run unit tests"
	@echo "  make data        - Generate synthetic dataset"
	@echo "  make train       - Train the model"
	@echo "  make evaluate    - Evaluate model performance"
	@echo "  make simulate    - Simulate daily retraining loop"
	@echo "  make visualize   - Generate visualizations"
	@echo "  make pipeline    - Run complete end-to-end pipeline"
	@echo "  make clean       - Clean generated files"
	@echo "  make notebook    - Launch marimo notebook"
	@echo ""

install:
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"

test:
	pytest tests/ -v --cov=src --cov-report=html
	@echo "✓ Tests complete. Coverage report in htmlcov/"

data:
	python scripts/generate_dataset.py
	@echo "✓ Dataset generated"

train:
	python src/training/train.py
	@echo "✓ Training complete"

evaluate:
	python src/evaluation/metrics.py
	@echo "✓ Evaluation complete"

simulate:
	python src/training/daily_retrain.py
	@echo "✓ Retraining simulation complete"

visualize:
	@echo "Generating visualizations..."
	@python -c "from pathlib import Path; from src.evaluation.visualizations import *; print('Visualizations ready')"

pipeline:
	python scripts/run_full_pipeline.py
	@echo "✓ Complete pipeline executed"

notebook:
	marimo edit notebooks/exploratory/01_data_exploration.py

clean:
	rm -rf data/interim/*
	rm -rf data/processed/*
	rm -rf models/*.npz
	rm -rf models/*.json
	rm -rf reports/figures/*
	rm -rf reports/html/*
	rm -rf __pycache__
	rm -rf src/__pycache__
	rm -rf src/*/__pycache__
	rm -rf tests/__pycache__
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf test_*.png
	@echo "✓ Cleaned generated files"

.DEFAULT_GOAL := help

