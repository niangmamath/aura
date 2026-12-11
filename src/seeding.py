"""Reproductibilité. Appeler set_seed AVANT chaque instanciation de modèle (corrige R2)."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # cuDNN déterministe quand possible — peut ralentir, acceptable en recherche.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
