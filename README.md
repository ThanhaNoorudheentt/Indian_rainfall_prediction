# Seasonal Rainfall Prediction (JJAS & OND)

Machine learning and deep-learning hybrid models for gridded seasonal rainfall forecasting over India using IMD daily gridded rainfall data (1901–2024) for the Southwest Monsoon (**JJAS**: June–September) and Post-Monsoon (**OND**: October–December) seasons.

---

## Repository Structure

```text
rainfall-prediction-research/
├── pyproject.toml                  # Package metadata, dependencies, ruff & pytest config
├── README.md
├── data/
│   ├── raw/                        # Place raw IMD daily NetCDF files (*.nc) here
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

### 2. Data & Shapefile Setup

Raw rainfall datasets and shapefiles are not tracked in Git. Before running preprocessing or spatial notebooks:

1. **IMD Gridded Rainfall Data (`.nc`)**:
   - Obtain daily India gridded rainfall NetCDF files (`*.nc`, 1901–2024) from [IMD Pune](https://www.imdpune.gov.in/) / [data.gov.in](https://data.gov.in/) / [Copernicus CDS](https://cds.climate.copernicus.eu/).
   - Place the `.nc` files in `data/raw/`.
2. **Natural Earth Admin-1 Shapefile**:
   - Download from [Natural Earth 10m Admin-1 States & Provinces](https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip).
   - Extract `.shp`, `.shx`, `.dbf`, `.prj`, `.cpg` into `data/ne_10m_admin_1_states_provinces/`.

### 3. Preprocess Raw NetCDF Data (Optional)

Run preprocessing to aggregate daily NetCDF files into `data/processed/JJAS.nc` and `data/processed/OND.nc` masked to India:

```bash
python scripts/preprocess.py --data-dir data
```

### 4. Train & Evaluate Models

```bash
python scripts/train_evaluate.py --seasons JJAS OND --models cnn_lstm cnn_xgb --n-jobs 6
```

### 5. Run Tests

```bash
pytest
```

