"""Synthetic-data unit tests for all 9 models and RainfallDataProcessor."""

import numpy as np
import pytest
import xarray as xr

from rainfall_prediction import RainfallDataProcessor
from rainfall_prediction.models import SUPPORTED_MODELS


@pytest.fixture
def synthetic_dataset() -> xr.Dataset:
    """Create a small (30 years x 2 lat x 2 lon) dataset with 1 sea NaN cell."""
    rng = np.random.default_rng(42)
    years = np.arange(1995, 2025)
    lats = np.array([10.0, 10.5])
    lons = np.array([76.0, 76.5])

    data = rng.uniform(500.0, 2500.0, size=(len(years), len(lats), len(lons))).astype(
        np.float32
    )
    # Mark one cell as sea (NaN) to verify masking
    data[:, 0, 1] = np.nan

    da = xr.DataArray(
        data,
        coords={"year": years, "latitude": lats, "longitude": lons},
        dims=("year", "latitude", "longitude"),
        name="RAINFALL",
    )
    return xr.Dataset({"RAINFALL": da})


def test_train_test_split_shapes(synthetic_dataset: xr.Dataset) -> None:
    dp = RainfallDataProcessor(synthetic_dataset)
    x_tr, y_tr, x_te, y_te = dp.train_test_split(split_year=2015, lookback=5)

    assert x_tr.sizes["lookback"] == 5
    assert int(y_tr.year.max()) == 2015
    assert int(y_te.year.min()) == 2016
    assert int(y_te.year.max()) == 2024


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_all_models_single_point(
    synthetic_dataset: xr.Dataset, model_name: str
) -> None:
    dp = RainfallDataProcessor(synthetic_dataset)
    res = dp.train_test_point(
        model_name, latitude=10.0, longitude=76.0, split_year=2015, lookback=5
    )

    assert set(["OBSERVED", "PREDICTED", "MAE", "RMSE", "MAE_MM", "RMSE_MM"]).issubset(
        res.data_vars
    )
    assert np.isfinite(float(res["MAE_MM"]))
    assert np.isfinite(float(res["RMSE_MM"]))


def test_grid_training_and_climatology(synthetic_dataset: xr.Dataset) -> None:
    dp = RainfallDataProcessor(synthetic_dataset)
    x_tr, y_tr, x_te, y_te = dp.train_test_split(split_year=2015, lookback=5)

    knn_res = dp.train_test_model(
        "knn", x_tr, y_tr, x_te, y_te, n_jobs=1, show_progress=False
    )
    clim_res = dp.train_test_climatology(y_tr, y_te)
    skill = dp.skill_score(knn_res, clim_res, metric="MAE_MM")

    # Sea cell (10.0, 76.5) must remain NaN; land cell (10.0, 76.0) must be finite
    assert np.isnan(float(knn_res["MAE_MM"].sel(latitude=10.0, longitude=76.5)))
    assert np.isfinite(float(knn_res["MAE_MM"].sel(latitude=10.0, longitude=76.0)))
    assert np.isfinite(float(skill.sel(latitude=10.0, longitude=76.0)))

