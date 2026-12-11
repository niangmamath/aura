"""Configuration centrale. Un dataclass, sérialisable, à sauvegarder avec chaque run."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Literal
import json
from pathlib import Path


ControllerKind = Literal[
    "fixed", "novelty", "error", "hybrid",
    "entropy", "uncertainty", "ratio", "random",
]
TaskKind = Literal["lorenz", "sinusoids", "regime_switch", "mackey_glass", "nyc_taxi", "etth1", "etth2", "ettm1", "sunspots", "chirp", "lorenz_drift", "regime_switch_3", "regime_switch_late", "nab_ambient_temp", "nab_machine_temp"]


@dataclass
class Config:
    # Reproductibilité
    seed: int = 42
    device: str = "cpu"  # overridé à l'exécution si CUDA dispo

    # Tâche
    task: TaskKind = "lorenz"

    # Lorenz
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    dt: float = 0.01
    burn_in: int = 2_000
    n_points: int = 14_000

    # Sinusoids / regime_switch
    n_points_synth: int = 10_000

    # Fenêtrage et split chronologique 70/15/15 (plus de test!)
    window: int = 64
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    batch_size: int = 128
    stride: int = 1  # pas entre fenêtres consécutives

    # Modèle commun
    hidden_size: int = 64

    # AURA
    alpha: float = 0.35
    use_slow_memory: bool = True
    memory_rate: float = 0.04
    controller: ControllerKind = "novelty"
    initial_gain: float = 1.0
    gain_min: float = 0.5
    gain_max: float = 2.5
    controller_rate: float = 0.015
    novelty_reference: float = 0.15
    error_reference: float = 0.05  # pour controller="error" / "hybrid"
    spectral_scale: float = 0.95   # rayon spectral cible de W récurrent (<1 marge sûre)

    # AURA v0.2 (Phase 5 B.2) : convex-mix retiré, g_max élargi, ref entropie/incertitude
    v2_alpha: float = 1.0          # pas de mix convexe (h = tanh(...) direct)
    v2_gain_max: float = 4.0
    v2_gain_min: float = 0.5
    v2_initial_gain: float = 1.2
    v2_spectral_scale: float = 1.1 # rho > 1 pour permettre lambda_max > 0
    v2_controller_rate: float = 0.02
    v2_entropy_reference: float = 0.05    # proxy entropie (volatilité sortie)
    v2_uncertainty_reference: float = 0.1 # log-sigma cible
    v2_ratio_reference: float = 1.0       # out_vol / in_vol cible (1 = équilibre)
    v2_ratio_eps: float = 0.01            # évite division par 0 quand in_vol tiny
    v2_random_scale: float = 0.05         # std du signal random (ablation causale)

    # Gradient Flossing (baseline) : pénalité Jacobien pour pousser lambda vers 0
    floss_weight: float = 0.01      # coefficient du terme de régularisation
    floss_target: float = 0.0       # cible log-norme (0 = bord du chaos)

    # Entraînement
    epochs: int = 30
    learning_rate: float = 1e-3
    grad_clip: float | None = 1.0
    patience: int = 8  # early stopping sur val

    # Évaluation
    autonomous_horizon: int = 200  # pas de prévision autonome rapportés
    n_seeds: int = 3               # rehaussé si budget le permet

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
