"""Deep-learning hybrid models (CNN-LSTM and CNN-XGBoost) for gridded rainfall."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from xgboost import XGBRegressor


class _CNNLSTMNet(nn.Module):
    """1D-CNN + LSTM network for sequential feature extraction and prediction."""

    def __init__(
        self,
        lookback: int = 8,
        cnn_channels: int = 16,
        kernel_size: int = 3,
        lstm_hidden: int = 16,
        dense_hidden: int = 8,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.conv = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=cnn_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, dense_hidden),
            nn.ReLU(),
            nn.Linear(dense_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv(x.unsqueeze(1)).permute(0, 2, 1)
        lstm_out, _ = self.lstm(c)
        return self.head(lstm_out[:, -1, :]).squeeze(-1)


class CNNLSTMRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible 1D-CNN + LSTM regressor."""

    def __init__(
        self,
        lookback: int = 8,
        cnn_channels: int = 16,
        kernel_size: int = 3,
        lstm_hidden: int = 16,
        dense_hidden: int = 8,
        lr: float = 0.015,
        epochs: int = 25,
        seed: int | None = 0,
    ) -> None:
        self.lookback = lookback
        self.cnn_channels = cnn_channels
        self.kernel_size = kernel_size
        self.lstm_hidden = lstm_hidden
        self.dense_hidden = dense_hidden
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.model: _CNNLSTMNet | None = None
        self.scaler_x: MinMaxScaler | None = None
        self.y_mean = 0.0
        self.y_std = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNLSTMRegressor":
        """Fit the CNN-LSTM network on lookback windows ``X`` and targets ``y``."""
        torch.set_num_threads(1)
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()

        self.scaler_x = MinMaxScaler()
        X_scaled = self.scaler_x.fit_transform(X)

        self.y_mean = float(y.mean())
        y_std = float(y.std())
        self.y_std = y_std if y_std > 1e-6 else 1.0
        y_scaled = (y - self.y_mean) / self.y_std

        self.model = _CNNLSTMNet(
            lookback=X.shape[1],
            cnn_channels=self.cnn_channels,
            kernel_size=self.kernel_size,
            lstm_hidden=self.lstm_hidden,
            dense_hidden=self.dense_hidden,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = criterion(self.model(X_tensor), y_tensor)
            loss.backward()
            optimizer.step()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict non-negative rainfall values for ``X``."""
        if self.model is None or self.scaler_x is None:
            raise RuntimeError("Model is not fitted yet.")

        torch.set_num_threads(1)
        X = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_x.transform(X)

        self.model.eval()
        with torch.no_grad():
            pred_scaled = self.model(torch.tensor(X_scaled, dtype=torch.float32)).cpu().numpy()

        pred = pred_scaled * self.y_std + self.y_mean
        return np.maximum(pred, 0.0)


class _CNNFeatureExtractor(nn.Module):
    """1D-CNN architecture for extracting latent temporal representations."""

    def __init__(
        self,
        lookback: int = 8,
        cnn_channels: int = 16,
        kernel_size: int = 3,
        latent_dim: int = 8,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=cnn_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(cnn_channels * 4, latent_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(latent_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.unsqueeze(1))).squeeze(-1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.features(x.unsqueeze(1))


class CNNXGBRegressor(BaseEstimator, RegressorMixin):
    """1D-CNN feature extractor coupled with an XGBoost regressor."""

    def __init__(
        self,
        lookback: int = 8,
        cnn_channels: int = 16,
        kernel_size: int = 3,
        latent_dim: int = 8,
        cnn_epochs: int = 20,
        cnn_lr: float = 0.015,
        n_estimators: int = 60,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        self.lookback = lookback
        self.cnn_channels = cnn_channels
        self.kernel_size = kernel_size
        self.latent_dim = latent_dim
        self.cnn_epochs = cnn_epochs
        self.cnn_lr = cnn_lr
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.cnn: _CNNFeatureExtractor | None = None
        self.xgb: XGBRegressor | None = None
        self.scaler_x: MinMaxScaler | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNXGBRegressor":
        """Train the 1D-CNN feature extractor, then fit XGBoost on raw + latent features."""
        torch.set_num_threads(1)
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()

        self.scaler_x = MinMaxScaler()
        X_scaled = self.scaler_x.fit_transform(X)

        y_mean = float(y.mean())
        y_std_raw = float(y.std())
        y_std = y_std_raw if y_std_raw > 1e-6 else 1.0
        y_norm = (y - y_mean) / y_std

        self.cnn = _CNNFeatureExtractor(
            lookback=X.shape[1],
            cnn_channels=self.cnn_channels,
            kernel_size=self.kernel_size,
            latent_dim=self.latent_dim,
        )

        optimizer = torch.optim.Adam(self.cnn.parameters(), lr=self.cnn_lr)
        criterion = nn.MSELoss()
        X_t = torch.tensor(X_scaled, dtype=torch.float32)
        y_t = torch.tensor(y_norm, dtype=torch.float32)

        self.cnn.train()
        for _ in range(self.cnn_epochs):
            optimizer.zero_grad()
            loss = criterion(self.cnn(X_t), y_t)
            loss.backward()
            optimizer.step()

        self.cnn.eval()
        feat_train = self.cnn.extract_features(X_t).cpu().numpy()
        X_hybrid_train = np.hstack([X, feat_train])

        self.xgb = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.seed,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        )
        self.xgb.fit(X_hybrid_train, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict non-negative rainfall values for ``X``."""
        if self.cnn is None or self.xgb is None or self.scaler_x is None:
            raise RuntimeError("Model is not fitted yet.")

        torch.set_num_threads(1)
        X = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_x.transform(X)

        self.cnn.eval()
        with torch.no_grad():
            feat_test = (
                self.cnn.extract_features(torch.tensor(X_scaled, dtype=torch.float32))
                .cpu()
                .numpy()
            )

        X_hybrid_test = np.hstack([X, feat_test])
        return np.maximum(self.xgb.predict(X_hybrid_test), 0.0)

