"""Neural network models (ELM, SeededELM, and Levenberg-Marquardt ANN)."""

import torch
from torch import nn


class ELM(nn.Module):
    """Extreme Learning Machine with radial-basis activated hidden layer.

    Parameters
    ----------
    n_input : int, optional
        Number of input features, by default 8.
    n_hidden : int, optional
        Number of RBF neurons in the hidden layer, by default 15.
    """

    def __init__(self, n_input: int = 8, n_hidden: int = 15) -> None:
        super().__init__()
        self.input_size = n_input
        self.hidden_size = n_hidden

        self.centers = nn.Parameter(torch.empty(n_hidden, n_input), requires_grad=False)
        self.sigma = nn.Parameter(torch.empty(n_hidden), requires_grad=False)
        self.beta = nn.Parameter(torch.zeros(n_hidden, 1), requires_grad=False)

    def hidden_layer(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RBF hidden-layer activations."""
        distances = torch.cdist(x, self.centers)
        return torch.exp(-(distances**2) / (2 * self.sigma**2))

    @torch.no_grad()
    def fit(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Fit output weights analytically via the Moore-Penrose pseudoinverse."""
        self._initialize_rbf(x)
        H = self.hidden_layer(x)
        beta = torch.linalg.pinv(H) @ y
        self.beta.copy_(beta)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate predictions for ``x``."""
        H = self.hidden_layer(x)
        return (H @ self.beta).squeeze(-1)

    @torch.no_grad()
    def _initialize_rbf(self, x_train: torch.Tensor) -> None:
        if x_train.ndim != 2:
            raise ValueError("x_train must have shape [n_samples, n_input].")

        n_samples, n_features = x_train.shape
        if n_features != self.input_size:
            raise ValueError(f"Expected {self.input_size} features, got {n_features}.")
        if n_samples < self.hidden_size:
            raise ValueError(
                f"Need at least {self.hidden_size} training samples, got {n_samples}."
            )

        indices = torch.randperm(n_samples, device=x_train.device)[: self.hidden_size]
        centers = x_train[indices]

        distances = torch.cdist(centers, centers)
        distances.fill_diagonal_(float("inf"))
        sigma = distances.min(dim=1).values.clamp_min(1e-8)

        self.centers.copy_(centers)
        self.sigma.copy_(sigma)


class SeededELM(ELM):
    """ELM with an optional seed controlling random center selection."""

    def __init__(
        self, n_input: int = 8, n_hidden: int = 15, seed: int | None = None
    ) -> None:
        super().__init__(n_input=n_input, n_hidden=n_hidden)
        self.seed = seed

    @torch.no_grad()
    def fit(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if self.seed is not None:
            torch.manual_seed(self.seed)
        super().fit(x, y)


class ANN(nn.Module):
    """Feed-forward ANN trained with Levenberg-Marquardt (Dash et al. 2018).

    Hidden activation is MATLAB-style ``radbas``: ``exp(-z^2)``, ``z = W1 x + b1``.
    Output layer is linear, and targets are standardized internally.
    """

    def __init__(
        self,
        n_input: int = 8,
        n_hidden: int = 20,
        max_epochs: int = 500,
        mu_init: float = 1e-3,
        mu_dec: float = 0.1,
        mu_inc: float = 10.0,
        mu_max: float = 1e10,
        min_grad: float = 1e-7,
        val_fraction: float = 0.15,
        patience: int = 6,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.input_size = n_input
        self.hidden_size = n_hidden
        self.max_epochs = max_epochs
        self.mu_init = mu_init
        self.mu_dec = mu_dec
        self.mu_inc = mu_inc
        self.mu_max = mu_max
        self.min_grad = min_grad
        self.val_fraction = val_fraction
        self.patience = patience
        self.seed = seed

        n_params = n_hidden * n_input + 2 * n_hidden + 1
        self.theta = nn.Parameter(torch.zeros(n_params), requires_grad=False)
        self.register_buffer("y_mean", torch.zeros(1))
        self.register_buffer("y_std", torch.ones(1))

    def _unpack(
        self, theta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H, D = self.hidden_size, self.input_size
        W1 = theta[: H * D].view(H, D)
        b1 = theta[H * D : H * D + H]
        W2 = theta[H * D + H : H * D + 2 * H]
        b2 = theta[-1]
        return W1, b1, W2, b2

    def _predict(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        W1, b1, W2, b2 = self._unpack(theta)
        h = torch.exp(-((x @ W1.T + b1) ** 2))
        return h @ W2 + b2

    def _jacobian(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Analytic Jacobian ``d(y_hat)/d(theta)`` of shape ``(n_samples, n_params)``."""
        W1, b1, W2, _ = self._unpack(theta)
        z = x @ W1.T + b1
        h = torch.exp(-(z**2))
        dz = W2 * h * (-2 * z)
        J_W1 = (dz.unsqueeze(2) * x.unsqueeze(1)).reshape(x.shape[0], -1)
        return torch.cat([J_W1, dz, h, torch.ones_like(h[:, :1])], dim=1)

    @torch.no_grad()
    def fit(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Train with Levenberg-Marquardt and optional validation early stopping."""
        y = y.reshape(-1)
        n = x.shape[0]

        gen = torch.Generator(device="cpu")
        if self.seed is not None:
            gen.manual_seed(self.seed)
        else:
            gen.seed()

        n_val = int(round(self.val_fraction * n)) if self.val_fraction > 0 else 0
        perm = torch.randperm(n, generator=gen)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        x_tr, y_tr = x[tr_idx], y[tr_idx]
        x_val, y_val = x[val_idx], y[val_idx]

        self.y_mean.copy_(y_tr.mean())
        self.y_std.copy_(y_tr.std().clamp_min(1e-8))
        yn_tr = (y_tr - self.y_mean) / self.y_std
        yn_val = (y_val - self.y_mean) / self.y_std

        theta = (
            torch.rand(self.theta.shape, generator=gen, dtype=x.dtype) * 2 - 1
        ).to(x.device)
        theta[-1] = 0.0
        eye = torch.eye(theta.numel(), dtype=x.dtype, device=x.device)

        e = yn_tr - self._predict(x_tr, theta)
        sse = e @ e
        mu = self.mu_init
        best_theta, best_val, fails = theta.clone(), float("inf"), 0

        for _ in range(self.max_epochs):
            J = self._jacobian(x_tr, theta)
            g = J.T @ e
            if g.abs().max() < self.min_grad:
                break
            A = J.T @ J

            improved = False
            while mu < self.mu_max:
                delta = torch.linalg.solve(A + mu * eye, g)
                e_new = yn_tr - self._predict(x_tr, theta + delta)
                sse_new = e_new @ e_new
                if sse_new < sse:
                    theta, e, sse = theta + delta, e_new, sse_new
                    mu = max(mu * self.mu_dec, 1e-20)
                    improved = True
                    break
                mu *= self.mu_inc
            if not improved:
                break

            if n_val > 0:
                ev = yn_val - self._predict(x_val, theta)
                val_sse = float(ev @ ev)
                if val_sse < best_val:
                    best_val, best_theta, fails = val_sse, theta.clone(), 0
                else:
                    fails += 1
                    if fails >= self.patience:
                        break

        self.theta.copy_(best_theta if n_val > 0 else theta)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate denormalized predictions for ``x``."""
        return self._predict(x, self.theta) * self.y_std + self.y_mean

