# Seasonal Rainfall Prediction (JJAS & OND)

Machine learning and deep-learning hybrid models for gridded seasonal rainfall forecasting over India using IMD daily gridded rainfall data (1901–2024) for the Southwest Monsoon (**JJAS**: June–September) and Post-Monsoon (**OND**: October–December) seasons.

---

## Repository Structure

```text
rainfall-prediction-research/
├── pyproject.toml                  # Package metadata, dependencies, ruff & pytest config
├── README.md
├── data/
│   ├── raw/                        # Raw IMD daily NetCDF archive (raw.zip via Git LFS)
│   ├── processed/                  # Generated seasonal NetCDF files (JJAS.nc, OND.nc)
│   └── ne_10m_admin_1_states_provinces/  # Natural Earth Admin-1 shapefile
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
└── results/
    ├── metrics/                    # Summary CSVs across models & seasons
    └── figures/                    # Temporal, bar, and spatial comparison plots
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
git lfs pull                        # Fetch data/raw/raw.zip if not already pulled
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Unzip & Preprocess Raw NetCDF Data

`data/raw/raw.zip` (tracked via Git LFS) and `data/ne_10m_admin_1_states_provinces/` are included in the repository. Unzip the raw `.nc` files and generate `data/processed/JJAS.nc` and `data/processed/OND.nc`:

```bash
unzip data/raw/raw.zip -d data/raw/
python scripts/preprocess.py --data-dir data
```

### 3. Train & Evaluate via CLI

```bash
python scripts/train_evaluate.py --seasons JJAS OND --models cnn_lstm cnn_xgb --n-jobs 6
```

### 4. Run Notebooks

Make sure `data/processed/JJAS.nc` and `data/processed/OND.nc` are generated first (Step 2). Install Jupyter inside the same `.venv` (or select `.venv` as your IDE kernel) and launch JupyterLab:

```bash
pip install jupyterlab
jupyter lab notebooks/
```

Notebooks in `notebooks/`:
- `01_jjas_baseline.ipynb` — JJAS baseline experiments and spatial visualizations
- `02_ond_baseline.ipynb` — OND baseline experiments and spatial visualizations
- `03_classical_and_neural_benchmarks.ipynb` — Full comparison of KNN, ELM, ANN, RBF, SVR, RF, XGB, and Climatology
- `04_cnn_hybrid_experiments.ipynb` — CNN-LSTM and CNN-XGBoost experiments and comparisons

