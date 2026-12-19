"""Tree-ensemble regression models (Random Forest and XGBoost)."""

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def make_rf(
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    max_features: float | str = 1.0,
    seed: int | None = None,
) -> RandomForestRegressor:
    """Create a single-threaded Random Forest regressor (parallelism is over grid cells)."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=seed,
        n_jobs=1,
    )


def make_xgb(
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_lambda: float = 1.0,
    seed: int | None = None,
) -> XGBRegressor:
    """Create a shallow, single-threaded XGBoost regressor for small per-cell series."""
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        verbosity=0,
    )

