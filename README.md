# Seasonal Rainfall Prediction (JJAS & OND)

Machine learning and deep-learning hybrid models for gridded seasonal rainfall forecasting over India/Kerala using IMD daily gridded rainfall data (1901–2024) for the Southwest Monsoon (**JJAS**: June–September) and Post-Monsoon (**OND**: October–December) seasons.

---

## Repository Structure

```text
rainfall-prediction-research/
├── pyproject.toml                  # Package metadata, dependencies, ruff & pytest config
├── README.md
├── src/
│   └── rainfall_prediction/
│       ├── __init__.py
│       ├── preprocessing.py        # DatasetPreprocessor (NetCDF aggregation + shapefile mask)
│       ├── processor.py            # Unified RainfallDataProcessor (split, grid/point train, metrics)
│       └── models/
│           ├── __init__.py         # Model registry (9 models)
│           ├── classical.py        # KNN, RBFNet, SVR
│           ├── neural.py           # ELM, SeededELM, ANN (Levenberg-Marquardt)
│           ├── trees.py            # Random Forest, XGBoost
│           └── deep_hybrid.py      # CNN-LSTM, CNN-XGBoost
├── scripts/
│   ├── preprocess.py               # CLI for NetCDF seasonal aggregation
│   └── train_evaluate.py           # CLI for training, benchmarking & figure generation
├── notebooks/
│   ├── 01_jjas_baseline.ipynb
│   ├── 02_ond_baseline.ipynb
│   ├── 03_classical_and_neural_benchmarks.ipynb
│   └── 04_cnn_hybrid_experiments.ipynb
├── results/
│   ├── metrics/                    # Summary CSVs across models & seasons
│   └── figures/                    # Temporal, bar, and spatial comparison plots
└── tests/
    └── test_models_and_processor.py
```

---

## Implemented Models

Each grid cell is modeled independently using a sliding window of `lookback` prior years (default `8`) to predict the next year's seasonal total, with training up to `split_year=2010` and evaluation over `2011–2024`:

- **Classical / Kernel**: `knn` (`KNeighborsRegressor`), `rbf` (`RBFNet` with k-means centers & ridge regression), `svr` (`SVR` with standardized targets)
- **Neural**: `elm` (`SeededELM` with RBF hidden layer & Moore-Penrose pseudoinverse), `ann` (Levenberg-Marquardt trained `radbas` network)
- **Tree Ensembles**: `rf` (`RandomForestRegressor`), `xgb` (`XGBRegressor`)
- **Deep Hybrids**: `cnn_lstm` (1D-CNN + LSTM), `cnn_xgb` (1D-CNN feature extractor + XGBoost)
- **Baseline**: `Climatology` (training-period mean per grid cell)

---

## Setup & Usage

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Preprocess Raw NetCDF Data (Optional)

Place IMD daily NetCDF files in `data/raw/*.nc` and the Natural Earth admin-1 shapefile in `data/ne_10m_admin_1_states_provinces/`, then run:

```bash
python scripts/preprocess.py --data-dir data --region Kerala
```

### 3. Train & Evaluate Models

```bash
python scripts/train_evaluate.py --seasons JJAS OND --models cnn_lstm cnn_xgb --n-jobs 6
```

### 4. Run Tests

```bash
pytest
```

