"""High-level forecaster with a fit / predict API.

Wraps the research-grade :class:`src.models.AURAv2` into a scikit-learn-style
estimator. Intended for developers integrating AURA into an AI product pipeline
without wiring the training loop themselves.

Example
-------
>>> import numpy as np
>>> from aura import AURAv2Forecaster
>>> series = np.sin(np.linspace(0, 20 * np.pi, 2000))
>>> model = AURAv2Forecaster(hidden_size=32, controller="entropy", epochs=5)
>>> model.fit(series)                                    # doctest: +SKIP
>>> y_hat = model.predict(series[-64:], horizon=100)     # doctest: +SKIP

Caveats (per the paper):
  - Works when the training distribution itself contains non-stationarity.
  - Does NOT help on quasi-periodic data (ETT, sunspots) or when training
    is stationary and only test time is non-stationary.
  - Four hyperparameters influence the controller (eta, g_min, g_max, ref);
    no universal defaults, tune per task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .models import AURAv2


@dataclass
class AURAv2Forecaster:
    """AURAv2 as a univariate autoregressive forecaster.

    Parameters
    ----------
    hidden_size : int
        Size of the recurrent hidden state. Default 64.
    controller : {"fixed", "entropy", "hybrid", "ratio", "novelty", "error",
                   "uncertainty", "random"}
        Gain controller type. Default "entropy" (the one validated in the paper).
    spectral_radius : float
        Initial spectral radius rho of the recurrent matrix W. Default 1.3.
    window : int
        Length of the training window (teacher-forced). Default 64.
    horizon : int
        Default auto-regressive forecast horizon used by :meth:`predict`.
    epochs : int
        Training epochs with early stopping. Default 20.
    patience : int
        Early-stopping patience in epochs. Default 5.
    lr : float
        Adam learning rate. Default 1e-3.
    batch_size : int
        Mini-batch size. Default 32.
    controller_rate : float
        Controller step size eta. Default 0.02.
    entropy_ref : float
        Reference volatility for the entropy controller. Default 0.05.
    device : str
        "cpu" or "cuda:0". Defaults to CPU.
    seed : int | None
        Reproducibility seed.
    """

    hidden_size: int = 64
    controller: str = "entropy"
    spectral_radius: float = 1.3
    window: int = 64
    horizon: int = 100
    epochs: int = 20
    patience: int = 5
    lr: float = 1e-3
    batch_size: int = 32
    controller_rate: float = 0.02
    entropy_ref: float = 0.05
    gain_min: float = 0.5
    gain_max: float = 4.0
    device: str = "cpu"
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._model: Optional[AURAv2] = None
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, series: np.ndarray, val_series: Optional[np.ndarray] = None) -> "AURAv2Forecaster":
        """Train the model on a 1-D numeric series.

        Parameters
        ----------
        series : 1-D np.ndarray
            Training series (univariate).
        val_series : 1-D np.ndarray, optional
            Validation series for early stopping. If omitted, 20 percent at
            the end of ``series`` is used.
        """
        import torch

        if self.seed is not None:
            torch.manual_seed(int(self.seed))
            np.random.seed(int(self.seed))

        series = np.asarray(series, dtype=np.float32).reshape(-1)
        if val_series is None:
            split = int(0.8 * len(series))
            train_arr, val_arr = series[:split], series[split:]
        else:
            train_arr = series
            val_arr = np.asarray(val_series, dtype=np.float32).reshape(-1)

        self._mean = float(train_arr.mean())
        self._std = float(train_arr.std() + 1e-8)
        tr_n = (train_arr - self._mean) / self._std
        va_n = (val_arr - self._mean) / self._std

        model = AURAv2(
            input_size=1,
            hidden_size=self.hidden_size,
            controller=self.controller,  # type: ignore[arg-type]
            initial_gain=max(self.gain_min + 0.1, min(self.gain_max - 0.1, 1.2)),
            gain_min=self.gain_min,
            gain_max=self.gain_max,
            controller_rate=self.controller_rate,
            entropy_reference=self.entropy_ref,
            spectral_scale=self.spectral_radius,
        ).to(self.device)

        optim = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()

        def batches(arr: np.ndarray):
            idx = np.arange(0, len(arr) - self.window - 1, self.window // 2)
            np.random.shuffle(idx)
            for b in range(0, len(idx), self.batch_size):
                js = idx[b : b + self.batch_size]
                x = np.stack([arr[j : j + self.window] for j in js])
                y = np.stack([arr[j + 1 : j + self.window + 1] for j in js])
                yield (
                    torch.from_numpy(x).unsqueeze(-1).to(self.device),
                    torch.from_numpy(y).unsqueeze(-1).to(self.device),
                )

        best_val = float("inf")
        bad = 0
        for ep in range(self.epochs):
            model.train()
            tr_losses = []
            for xb, yb in batches(tr_n):
                optim.zero_grad()
                yh = model(xb)
                loss = loss_fn(yh, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                tr_losses.append(float(loss.item()))
            model.eval()
            with torch.no_grad():
                val_losses = []
                for xb, yb in batches(va_n):
                    yh = model(xb)
                    val_losses.append(float(loss_fn(yh, yb).item()))
            tr = float(np.mean(tr_losses)) if tr_losses else float("nan")
            vl = float(np.mean(val_losses)) if val_losses else float("nan")
            self._history.append({"epoch": ep, "train_mse": tr, "val_mse": vl})
            if vl < best_val - 1e-6:
                best_val = vl
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        self._model = model
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, context: np.ndarray, horizon: Optional[int] = None) -> np.ndarray:
        """Auto-regressive forecast.

        Parameters
        ----------
        context : 1-D np.ndarray
            Recent history used to warm up the hidden state (length >= 1).
        horizon : int, optional
            Number of future steps to forecast. Defaults to ``self.horizon``.
        """
        import torch

        if self._model is None:
            raise RuntimeError("call fit() before predict()")
        horizon = int(horizon or self.horizon)
        ctx = np.asarray(context, dtype=np.float32).reshape(-1)
        ctx_n = (ctx - self._mean) / self._std
        x = torch.from_numpy(ctx_n).view(1, -1, 1).to(self.device)

        self._model.eval()
        out = []
        with torch.no_grad():
            # Warm up on the context.
            _ = self._model(x)
            # Then roll out horizon steps by feeding the last prediction back.
            last = x
            for _ in range(horizon):
                y = self._model(last)[:, -1:, :]
                out.append(float(y.item()))
                last = torch.cat([last[:, 1:, :], y], dim=1)
        return np.asarray(out, dtype=np.float32) * self._std + self._mean

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def history(self) -> list[dict]:
        """Training history: one dict per epoch with train_mse / val_mse."""
        return list(self._history)

    @property
    def module(self) -> AURAv2:
        """The underlying :class:`AURAv2` ``nn.Module`` (after fit)."""
        if self._model is None:
            raise RuntimeError("call fit() before accessing .module")
        return self._model
