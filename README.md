# Home Credit Default Risk

Predict loan default probability from multi-table relational data. Built as an end-to-end ML system: from raw data ingestion through feature engineering, modeling, and production API serving with explainable predictions.

## Problem

Home Credit serves unbanked populations who lack traditional credit history. The challenge: predict whether a loan applicant will default, using 7 relational tables of application, bureau, and payment data.

**Kaggle:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)

## What makes this project interesting

- **Multi-table feature engineering** — 7 source tables joined and aggregated into 300+ features
- **Explainable predictions** — SHAP-based explanations for every risk score (FinTech regulatory requirement)
- **Business-aware optimization** — threshold tuned to minimize real-world cost, not just AUC
- **Production-ready** — FastAPI serving with per-prediction explanations

## Project structure

```
home-credit-risk/
├── data/
│   ├── raw/              # Kaggle CSV files (not committed)
│   └── processed/        # Engineered feature sets
├── notebooks/            # EDA and experimentation
├── src/
│   ├── data/             # Data loading, cleaning, joins
│   ├── features/         # Feature engineering pipelines
│   ├── models/           # Training, evaluation, selection
│   └── api/              # FastAPI serving
├── tests/
├── DECISIONS.md          # Every trade-off documented
├── pyproject.toml
└── README.md
```

## Stack

- Python 3.12, uv
- LightGBM, XGBoost, CatBoost
- Optuna (hyperparameter tuning)
- SHAP (explainability)
- FastAPI (serving)
- scikit-learn (preprocessing, pipelines)

## Setup

```bash
# Install dependencies
uv sync

# Download data from Kaggle
kaggle competitions download -c home-credit-default-risk -p data/raw/
unzip data/raw/home-credit-default-risk.zip -d data/raw/

# Run EDA notebook
uv run jupyter lab notebooks/

# Train model
uv run python -m src.models.train

# Start API
uv run uvicorn src.api.main:app --reload
```

## Approach

See [DECISIONS.md](DECISIONS.md) for detailed reasoning behind every choice.

1. **EDA** — Profile all 7 tables, understand relationships, assess class imbalance
2. **Feature Engineering** — Aggregate bureau, payment, and credit card histories into applicant-level features
3. **Modeling** — Compare LightGBM, XGBoost, CatBoost with stratified 5-fold CV
4. **Explainability** — SHAP values for global and per-prediction explanations
5. **Optimization** — Business-aware threshold tuning
6. **Serving** — FastAPI endpoint returning risk score + SHAP explanation
