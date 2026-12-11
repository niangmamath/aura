"""Quickstart: fit AURAv2 on a non-stationary synthetic series and forecast.

Run: python examples/quickstart.py
"""
from __future__ import annotations

import numpy as np

from aura import AURAv2Forecaster


def regime_switch(n: int = 3000, seed: int = 0) -> np.ndarray:
    """Piecewise-sinusoidal signal with a frequency switch at 60%."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    switch = int(0.6 * n)
    f1, f2 = 0.03, 0.09
    y = np.empty(n, dtype=np.float32)
    y[:switch] = np.sin(2 * np.pi * f1 * t[:switch])
    y[switch:] = np.sin(2 * np.pi * f2 * t[switch:])
    return y + rng.normal(scale=0.02, size=n).astype(np.float32)


def main() -> None:
    series = regime_switch()
    train, test = series[:-200], series[-200:]

    model = AURAv2Forecaster(
        hidden_size=32,
        controller="entropy",
        spectral_radius=1.3,
        window=64,
        horizon=100,
        epochs=5,
        seed=1,
    )
    model.fit(train)

    y_hat = model.predict(train[-64:], horizon=100)
    rmse = float(np.sqrt(np.mean((y_hat - test[:100]) ** 2)))
    print(f"RMSE at horizon 100: {rmse:.3f}")
    print(f"Training history (last 3 epochs): {model.history[-3:]}")


if __name__ == "__main__":
    main()
