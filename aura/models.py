"""Public re-export of the AURAv2 nn.Module from the research sources.

This thin wrapper exists so that end users import ``aura.AURAv2`` rather than
the internal path ``src.models.AURAv2``. The internal module is kept for the
reproducibility scripts in ``scripts/`` which match the paper's phases.
"""
from __future__ import annotations

import sys as _sys
import pathlib as _pathlib

_ROOT = _pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from src.models import AURAv2  # re-export

__all__ = ["AURAv2"]
