"""Smoke tests for the public aura.* API. Run: pytest tests/"""
from __future__ import annotations

import numpy as np
import torch

import aura
from aura import AURAv2, AURAv2Forecaster
from aura.controllers import (
    EntropyController,
    FixedController,
    RandomController,
    RatioController,
)


def test_version_present():
    assert isinstance(aura.__version__, str)


def test_auram_module_forward():
    model = AURAv2(input_size=1, hidden_size=8, controller="entropy")
    x = torch.randn(2, 20, 1)
    y = model(x)
    assert y.shape == (2, 20, 1)


def test_auram_module_backward():
    model = AURAv2(input_size=1, hidden_size=8, controller="entropy")
    x = torch.randn(2, 10, 1)
    y = model(x).sum()
    y.backward()
    # W must receive a gradient; the gain is detached and its path does not.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"


def test_forecaster_fit_predict():
    rng = np.random.default_rng(0)
    series = np.sin(np.linspace(0, 8 * np.pi, 400)).astype(np.float32)
    series += rng.normal(scale=0.01, size=series.shape).astype(np.float32)
    model = AURAv2Forecaster(hidden_size=8, epochs=2, window=32, horizon=10, seed=0)
    model.fit(series)
    pred = model.predict(series[-32:], horizon=10)
    assert pred.shape == (10,)
    assert np.isfinite(pred).all()


def test_controllers_shapes():
    ec = EntropyController(ref=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    fc = FixedController(initial_gain=1.0)
    rc = RandomController(scale=0.05, eta=0.02, g_bounds=(0.5, 4.0))
    rac = RatioController(ref=1.0, eta=0.02, g_bounds=(0.5, 4.0))
    g = ec.step(np.array([0.3]), np.array([0.0]))
    assert isinstance(g, float)
    assert fc.step() == 1.0
    assert isinstance(rc.step(), float)
    assert isinstance(rac.step(np.array([0.5]), np.array([0.0]),
                              np.array([0.4]), np.array([0.0])), float)


def test_controller_reset():
    ec = EntropyController(initial_gain=1.2, ref=0.0, eta=0.5, g_bounds=(0.0, 10.0))
    ec.step(np.array([10.0]), np.array([0.0]))
    assert ec.gain > 1.2
    ec.reset()
    assert ec.gain == 1.2
