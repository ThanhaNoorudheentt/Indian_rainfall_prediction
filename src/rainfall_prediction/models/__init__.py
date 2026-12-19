"""Model registry and public exports for rainfall prediction."""

from rainfall_prediction.models.classical import KNN, RBFNet, make_svr
from rainfall_prediction.models.deep_hybrid import CNNLSTMRegressor, CNNXGBRegressor
from rainfall_prediction.models.neural import ANN, ELM, SeededELM
from rainfall_prediction.models.trees import make_rf, make_xgb

SUPPORTED_MODELS = (
    "knn",
    "elm",
    "ann",
    "rbf",
    "svr",
    "rf",
    "xgb",
    "cnn_lstm",
    "cnn_xgb",
)

__all__ = [
    "ANN",
    "CNNLSTMRegressor",
    "CNNXGBRegressor",
    "ELM",
    "KNN",
    "RBFNet",
    "SUPPORTED_MODELS",
    "SeededELM",
    "make_rf",
    "make_svr",
    "make_xgb",
]

