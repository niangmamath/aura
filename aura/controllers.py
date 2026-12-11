"""Stand-alone gain controllers.

A controller takes the latest observations and returns an updated gain scalar.
It carries no gradient: its state and outputs are plain numpy / detached tensors.
Use this when you want to plug the AURA control mechanism into your own RNN,
Transformer, or state-space model without inheriting the whole architecture.

Typical loop:

    ctrl = EntropyController(ref=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    g = ctrl.initial_gain
    for y, y_prev in zip(outputs[1:], outputs[:-1]):
        g = ctrl.step(y, y_prev)
        # multiply your recurrent product by g in your own forward pass
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _as_scalar(x) -> float:
    """Reduce any array / tensor-like to a scalar float (mean of absolute values)."""
    try:
        import torch  # noqa: WPS433
        if isinstance(x, torch.Tensor):
            return float(x.detach().abs().mean().item())
    except ImportError:  # pragma: no cover
        pass
    arr = np.asarray(x, dtype=np.float64)
    return float(np.abs(arr).mean())


@dataclass
class _ControllerBase:
    """Shared gain state and clipping."""

    initial_gain: float = 1.2
    g_bounds: Tuple[float, float] = (0.5, 4.0)
    eta: float = 0.02

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset the gain to its initial value."""
        self._g = float(self.initial_gain)

    @property
    def gain(self) -> float:
        """Current gain, after any updates."""
        return self._g

    def _update(self, signal: float) -> float:
        g_min, g_max = self.g_bounds
        self._g = float(np.clip(self._g + self.eta * signal, g_min, g_max))
        return self._g


@dataclass
class FixedController(_ControllerBase):
    """Constant-gain baseline. ``step(*args)`` returns ``initial_gain`` unchanged."""

    def step(self, *_args, **_kwargs) -> float:
        return self._g


@dataclass
class EntropyController(_ControllerBase):
    """Gain driven by the model's own output volatility.

    signal_t = |y_t - y_{t-1}| - ref
    g_t = clip(g_{t-1} + eta * signal_t, g_bounds)

    This is the controller studied in the AURA paper (p=0.003, d=0.87 on
    frozen W; p=0.024, d=0.62 on trainable W).
    """

    ref: float = 0.05

    def step(self, y_t, y_prev) -> float:
        vol = _as_scalar(np.asarray(y_t) - np.asarray(y_prev))
        return self._update(vol - self.ref)


@dataclass
class RandomController(_ControllerBase):
    """Causal ablation baseline.

    signal_t ~ N(0, scale^2), carrying no information about the dynamics.
    Used in the paper's Phase 15bis to show that it is the informativeness
    of the entropy signal (not the mere motion of the gain) that drives
    the benefit.
    """

    scale: float = 0.05

    def step(self, *_args, **_kwargs) -> float:
        return self._update(float(np.random.randn()) * self.scale)


@dataclass
class RatioController(_ControllerBase):
    """Self-regulating gain driven by the output/input volatility ratio.

    signal_t = ref - out_vol / (in_vol + eps)
      -> raises gain when the model is under-signalling (ratio < 1),
         lowers it when the model is over-chaotic (ratio > 1).
    """

    ref: float = 1.0
    eps: float = 0.01

    def step(self, y_t, y_prev, x_t, x_prev) -> float:
        out_vol = _as_scalar(np.asarray(y_t) - np.asarray(y_prev))
        in_vol = _as_scalar(np.asarray(x_t) - np.asarray(x_prev))
        ratio = out_vol / (in_vol + self.eps)
        return self._update(self.ref - ratio)
