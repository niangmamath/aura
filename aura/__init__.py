"""AURA - Adaptive Unstable-Recurrent Architecture.

A PyTorch package for recurrent forecasting with a non-differentiable,
detached gain controller that keeps the hidden state near the edge of chaos
on non-stationary data.

Three integration levels:

  Level A - High-level forecaster (scikit-learn-like):
    from aura import AURAv2Forecaster
    model = AURAv2Forecaster(hidden_size=64, controller="entropy")
    model.fit(series)
    y_hat = model.predict(horizon=100)

  Level B - PyTorch Module as a drop-in cell/model:
    from aura import AURAv2
    model = AURAv2(input_size=1, hidden_size=64, controller="entropy")
    predictions = model(batch_sequence)   # [B, T, D] -> [B, T, D]

  Level C - Controller alone, for custom architectures:
    from aura.controllers import EntropyController
    ctrl = EntropyController(ref=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    g_t = ctrl.step(y_t, y_prev)   # scalar per sample

See examples/ for working scripts.

The full research paper is in docs/AURA_article.docx.
"""
from __future__ import annotations

from .forecaster import AURAv2Forecaster
from .models import AURAv2
from . import controllers

__all__ = [
    "AURAv2Forecaster",
    "AURAv2",
    "controllers",
    "__version__",
]

__version__ = "0.1.0"
