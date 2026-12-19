"""Unified data processor for gridded seasonal rainfall prediction."""

from typing import Any

import numpy as np
import torch
import xarray as xr
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from rainfall_prediction.models import (
    ANN,
    KNN,
    CNNLSTMRegressor,
    CNNXGBRegressor,
    RBFNet,
    SeededELM,
    make_rf,
    make_svr,
    make_xgb,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover

    def tqdm(x: Any, **kwargs: Any) -> Any:
        return x


_MODEL_ALIASES = {
    "cnn-lstm": "cnn_lstm",
    "cnn-xgb": "cnn_xgb",
    "cnn_xgboost": "cnn_xgb",
    "cnn-xgboost": "cnn_xgb",
}


def _normalize_model_name(model_name: str) -> str:
    name = model_name.lower().strip()
    return _MODEL_ALIASES.get(name, name)


def _fit_predict_point_raw(
    model_name: str,
    x_train_pt: np.ndarray,
    y_train_pt: np.ndarray,
    x_test_pt: np.ndarray,
    kwargs: dict[str, Any],
) -> np.ndarray:
    """Fit and predict a single grid point's time series for any supported model."""
    name = _normalize_model_name(model_name)

    if name == "knn":
        model = make_pipeline(MinMaxScaler(), KNN(**kwargs))
        model.fit(x_train_pt, y_train_pt)
        return np.asarray(model.predict(x_test_pt)).ravel()

    if name in ("elm", "ann"):
        scaler = MinMaxScaler()
        xtr = scaler.fit_transform(x_train_pt)
        xte = scaler.transform(x_test_pt)
        n_in = xtr.shape[1]
        net = SeededELM(n_input=n_in, **kwargs) if name == "elm" else ANN(n_input=n_in, **kwargs)
        net = net.double()
        net.fit(
            torch.tensor(xtr, dtype=torch.float64),
            torch.tensor(y_train_pt, dtype=torch.float64).reshape(-1, 1),
        )
        return net(torch.tensor(xte, dtype=torch.float64)).detach().numpy().ravel()

    if name in ("rbf", "svr"):
        scaler = MinMaxScaler()
        xtr = scaler.fit_transform(x_train_pt)
        xte = scaler.transform(x_test_pt)
        model = RBFNet(**kwargs) if name == "rbf" else make_svr(**kwargs)
        model.fit(xtr, y_train_pt)
        return np.asarray(model.predict(xte)).ravel()

    if name in ("rf", "xgb"):
        model = make_rf(**kwargs) if name == "rf" else make_xgb(**kwargs)
        model.fit(x_train_pt, y_train_pt)
        return np.asarray(model.predict(x_test_pt)).ravel()

    if name == "cnn_lstm":
        model = CNNLSTMRegressor(**kwargs)
        model.fit(x_train_pt, y_train_pt)
        return np.asarray(model.predict(x_test_pt)).ravel()

    if name == "cnn_xgb":
        model = CNNXGBRegressor(**kwargs)
        model.fit(x_train_pt, y_train_pt)
        return np.asarray(model.predict(x_test_pt)).ravel()

    raise ValueError(
        f"Unknown model {model_name!r}. Choose from: "
        "knn, elm, ann, rbf, svr, rf, xgb, cnn_lstm, cnn_xgb."
    )


class RainfallDataProcessor:
    """Split, train, and evaluate per-grid-point rainfall prediction models.

    Parameters
    ----------
    data : xr.Dataset
        Dataset containing a ``RAINFALL`` variable with dims ``(year, latitude, longitude)``.
    """

    def __init__(self, data: xr.Dataset) -> None:
        self.rainfall_da = data["RAINFALL"].sortby("year")

    def train_test_split(
        self,
        split_year: int,
        lookback: int,
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
        """Split the rainfall series and construct sliding-window samples."""
        da = self.rainfall_da
        train_da = da.sel(year=da.year <= split_year)
        test_da = da.sel(year=da.year > split_year - lookback)

        x_train, y_train = self._make_windows(train_da, lookback)
        x_test, y_test = self._make_windows(test_da, lookback)
        return x_train, y_train, x_test, y_test

    def train_test_model(
        self,
        model_name: str,
        x_train: xr.DataArray,
        y_train: xr.DataArray,
        x_test: xr.DataArray,
        y_test: xr.DataArray,
        n_jobs: int = 1,
        show_progress: bool = True,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Train and evaluate ``model_name`` independently at every valid land grid cell."""
        preds_grid = xr.DataArray(
            np.full(y_test.shape, np.nan, dtype=np.float32),
            dims=y_test.dims,
            coords=y_test.coords,
            name="predictions",
        )

        is_valid = self.rainfall_da.isel(year=0).notnull()
        lats = x_train.coords["latitude"].values
        lons = x_train.coords["longitude"].values

        valid_points = [
            (lat, lon)
            for lat in lats
            for lon in lons
            if bool(is_valid.sel(latitude=lat, longitude=lon))
        ]

        filtered_points: list[tuple[Any, Any]] = []
        train_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        n_skipped = 0

        for lat, lon in valid_points:
            sel = {"latitude": lat, "longitude": lon}
            xtr = x_train.sel(sel).to_numpy()
            ytr = y_train.sel(sel).to_numpy()
            xte = x_test.sel(sel).to_numpy()
            if np.isnan(xtr).any() or np.isnan(ytr).any() or np.isnan(xte).any():
                n_skipped += 1
                continue
            filtered_points.append((lat, lon))
            train_data.append((xtr, ytr, xte))

        if n_skipped:
            print(f"Skipped {n_skipped} grid points with missing values.")

        if n_jobs > 1:
            preds_list = Parallel(n_jobs=n_jobs, verbose=5 if show_progress else 0)(
                delayed(_fit_predict_point_raw)(model_name, xtr, ytr, xte, kwargs)
                for xtr, ytr, xte in train_data
            )
        else:
            iterator = tqdm(
                train_data,
                desc=model_name.upper(),
                disable=not show_progress,
            )
            preds_list = [
                _fit_predict_point_raw(model_name, xtr, ytr, xte, kwargs)
                for xtr, ytr, xte in iterator
            ]

        for (lat, lon), pred in zip(filtered_points, preds_list, strict=True):
            preds_grid.loc[{"latitude": lat, "longitude": lon}] = pred

        metrics = self._calc_perf_metrics(preds_grid, y_test)
        return xr.Dataset({"PREDICTIONS": preds_grid, **metrics})

    def train_test_point(
        self,
        model_name: str,
        latitude: float,
        longitude: float,
        split_year: int = 2010,
        lookback: int = 8,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Train and evaluate one model on a single nearest grid point."""
        x_tr, y_tr, x_te, y_te = self.train_test_split(split_year, lookback)
        sel = {"latitude": latitude, "longitude": longitude}

        xtr = x_tr.sel(sel, method="nearest").to_numpy()
        ytr = y_tr.sel(sel, method="nearest").to_numpy()
        xte = x_te.sel(sel, method="nearest").to_numpy()
        obs = y_te.sel(sel, method="nearest")

        pred = _fit_predict_point_raw(model_name, xtr, ytr, xte, kwargs)
        prd = xr.DataArray(pred, coords=obs.coords, dims=obs.dims)

        rel = (obs - prd) / obs.where(obs != 0)
        return xr.Dataset(
            {
                "OBSERVED": obs,
                "PREDICTED": prd,
                "MAE": 100 * abs(rel).mean(),
                "RMSE": 100 * np.sqrt((rel**2).mean()),
                "MAE_MM": abs(obs - prd).mean(),
                "RMSE_MM": np.sqrt(((obs - prd) ** 2).mean()),
            }
        )

    def train_test_climatology(
        self, y_train: xr.DataArray, y_test: xr.DataArray
    ) -> xr.Dataset:
        """Baseline predicting the training-period mean rainfall at every grid cell."""
        clim = y_train.mean(dim="year")
        preds = (
            clim.broadcast_like(y_test)
            .transpose(*y_test.dims)
            .where(y_test.notnull())
            .astype("float32")
            .rename("predictions")
        )
        return xr.Dataset({"PREDICTIONS": preds, **self._calc_perf_metrics(preds, y_test)})

    def with_metrics(self, result: xr.Dataset, y_test: xr.DataArray) -> xr.Dataset:
        """Recompute all metrics from a cached result's ``PREDICTIONS``."""
        preds = result["PREDICTIONS"]
        return xr.Dataset({"PREDICTIONS": preds, **self._calc_perf_metrics(preds, y_test)})

    @staticmethod
    def skill_score(
        result: xr.Dataset, reference: xr.Dataset, metric: str = "MAE_MM"
    ) -> xr.DataArray:
        """Per-cell skill score: ``1 - error_model / error_reference``."""
        ref = reference[metric]
        return 1 - result[metric] / ref.where(ref > 0)

    # Convenience aliases matching earlier notebook APIs
    def train_test_knn(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("knn", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_elm(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("elm", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_ann(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("ann", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_rbf(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("rbf", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_svr(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("svr", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_rf(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("rf", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_xgb(self, x_tr, y_tr, x_te, y_te, **kwargs) -> xr.Dataset:
        return self.train_test_model("xgb", x_tr, y_tr, x_te, y_te, **kwargs)

    def train_test_cnn_lstm(self, x_tr, y_tr, x_te, y_te, n_jobs: int = 4, **kwargs) -> xr.Dataset:
        return self.train_test_model("cnn_lstm", x_tr, y_tr, x_te, y_te, n_jobs=n_jobs, **kwargs)

    def train_test_cnn_xgb(self, x_tr, y_tr, x_te, y_te, n_jobs: int = 4, **kwargs) -> xr.Dataset:
        return self.train_test_model("cnn_xgb", x_tr, y_tr, x_te, y_te, n_jobs=n_jobs, **kwargs)

    @staticmethod
    def _calc_perf_metrics(
        predictions: xr.DataArray, actuals: xr.DataArray
    ) -> dict[str, xr.DataArray]:
        """Compute percentage (Dash et al. 2018) and millimeter error metrics."""
        predictions, actuals = xr.align(predictions, actuals, join="inner")
        error = actuals - predictions
        rel = error / actuals.where(actuals != 0)

        return {
            "MAE": 100 * abs(rel).mean(dim="year"),
            "RMSE": 100 * np.sqrt((rel**2).mean(dim="year")),
            "MAE_MM": abs(error).mean(dim="year"),
            "RMSE_MM": np.sqrt((error**2).mean(dim="year")),
            "BIAS_MM": (predictions - actuals).mean(dim="year"),
        }

    @staticmethod
    def _make_windows(
        da: xr.DataArray, window_size: int
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Create sliding-window ``(X, y)`` arrays from ``(year, lat, lon)`` data."""
        if da.sizes["year"] <= window_size:
            raise ValueError("Not enough time steps for the selected lookback.")

        windows = (
            da.rolling(year=window_size + 1)
            .construct("lookback")
            .isel(year=slice(window_size, None))
        )
        return windows.isel(lookback=slice(None, -1)), windows.isel(lookback=-1)

