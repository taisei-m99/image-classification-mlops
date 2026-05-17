.DEFAULT_GOAL := help

CONFIG ?= configs/stanfordcars.yaml
DATASET ?= stanfordcars
SIZE ?= 1800

.PHONY: help setup lint format test coverage clean train crop upload upload-dry eda

# Initial Setup
setup: ## Install dependencies (uv sync)
	uv sync --native-tls --extra dev

# Develop
lint: ## Run ruff linter
	uv run ruff check training_job/

format: ## Run ruff formatter
	uv run ruff format training_job/

test: ## Run all tests
	uv run pytest tests/ -v

coverage: ## Run tests with coverage report
	uv run pytest tests/ --cov --cov-report=term-missing

clean: ## Remove caches and temp files
	bash scripts/clean.sh

# EDA
eda: ## Launch JupyterLab for exploratory data analysis
	uv run --extra eda jupyter lab

# Data Preprocessing
crop: ## Center-crop images (DATASET=stanfordcars SIZE=1800)
	uv run python tools/crop_images.py --dataset $(DATASET) --size $(SIZE)

upload: ## Upload dataset to S3 (DATASET=stanfordcars)
	uv run python tools/upload_to_s3.py --dataset $(DATASET)

upload-dry: ## Dry-run upload (DATASET=stanfordcars)
	uv run python tools/upload_to_s3.py --dataset $(DATASET) --dry-run

# Model Training
train: ## Launch SageMaker training job (CONFIG=configs/xxx.yaml)
	cd training_job && uv run python run_sagemaker_train.py --config $(CONFIG)
