"""Pipeline de données.

Corrige :
- B1 : une seule intégration RK4 (la boucle morte du script original est supprimée).
- B4 : split chronologique strict 70/15/15 train/val/test.
- R1 (partiel) : fenêtres glissantes calculées SÉPARÉMENT dans chaque segment,
  donc jamais à cheval sur la frontière, aucune fuite.

Normalisation ajustée UNIQUEMENT sur le train, puis appliquée aux trois segments.

Trois tâches disponibles :
- "lorenz"        : série chaotique classique (coord. x).
- "sinusoids"     : somme de trois sinusoïdes incommensurables (non chaotique).
- "regime_switch" : sinusoïde dont la fréquence saute à mi-parcours
                    (teste H1 — adaptation à un changement de distribution).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import Config


# ----------------------------------------------------------------------
# Lorenz (RK4, une seule boucle)
# ----------------------------------------------------------------------

def _lorenz_rhs(state: np.ndarray, sigma: float, rho: float, beta: float) -> np.ndarray:
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=np.float64)


def generate_lorenz(
    cfg: Config,
    initial_state: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Intègre Lorenz par RK4 et renvoie la trajectoire APRÈS burn-in, forme (N, 3)."""
    n_total = cfg.n_points + cfg.burn_in
    traj = np.empty((n_total, 3), dtype=np.float64)
    state = np.array(initial_state, dtype=np.float64)
    s, r, b, dt = cfg.sigma, cfg.rho, cfg.beta, cfg.dt
    for i in range(n_total):
        k1 = _lorenz_rhs(state, s, r, b)
        k2 = _lorenz_rhs(state + 0.5 * dt * k1, s, r, b)
        k3 = _lorenz_rhs(state + 0.5 * dt * k2, s, r, b)
        k4 = _lorenz_rhs(state + dt * k3, s, r, b)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[i] = state
    return traj[cfg.burn_in:]


# ----------------------------------------------------------------------
# Tâches non chaotiques
# ----------------------------------------------------------------------

def generate_sinusoids(cfg: Config) -> np.ndarray:
    """Somme de trois sinusoïdes à fréquences incommensurables, périodique presque sûr."""
    t = np.arange(cfg.n_points_synth) * cfg.dt
    y = (
        1.0 * np.sin(2 * np.pi * 0.3 * t)
        + 0.6 * np.sin(2 * np.pi * 1.1 * t + 0.4)
        + 0.3 * np.sin(2 * np.pi * np.sqrt(2) * t + 1.3)
    )
    return y.astype(np.float64)


def generate_regime_switch(cfg: Config) -> np.ndarray:
    """Sinusoïde dont la fréquence double à mi-chemin. Test de H1 (adaptation)."""
    n = cfg.n_points_synth
    t = np.arange(n) * cfg.dt
    half = n // 2
    f1, f2 = 0.3, 0.9
    y = np.empty(n, dtype=np.float64)
    y[:half] = np.sin(2 * np.pi * f1 * t[:half])
    y[half:] = np.sin(2 * np.pi * f2 * t[half:] + 2 * np.pi * (f1 - f2) * t[half])
    return y


def generate_regime_switch_late(cfg: Config) -> np.ndarray:
    """Switch TARDIF (a 85% de la serie) : train + val ne voient que f1.
    Test seul contient la transition f1 -> f2 : scenario drift reel.
    Pour Phase 17 (test-time adaptation sans retrain)."""
    n = cfg.n_points_synth
    t = np.arange(n) * cfg.dt
    switch = int(0.85 * n)  # 85% : apres train (70%) et val (15%)
    f1, f2 = 0.3, 0.9
    y = np.empty(n, dtype=np.float64)
    y[:switch] = np.sin(2 * np.pi * f1 * t[:switch])
    y[switch:] = np.sin(2 * np.pi * f2 * t[switch:] + 2 * np.pi * (f1 - f2) * t[switch])
    return y


def generate_regime_switch_3(cfg: Config) -> np.ndarray:
    """3 switches de frequence : f1 -> f2 -> f3 -> f4 aux 1/4, 2/4, 3/4.
    Plus de non-stationnarite que regime_switch classique."""
    n = cfg.n_points_synth
    t = np.arange(n) * cfg.dt
    q = n // 4
    freqs = [0.25, 0.6, 0.35, 0.9]
    y = np.empty(n, dtype=np.float64)
    phase = 0.0
    last_f = freqs[0]
    last_t = 0.0
    for i, f in enumerate(freqs):
        s = i * q
        e = (i + 1) * q if i < 3 else n
        # ajuste phase pour continuite
        phase += 2 * np.pi * (last_f - f) * last_t
        y[s:e] = np.sin(2 * np.pi * f * t[s:e] + phase)
        last_f = f
        last_t = t[e - 1] if e > 0 else 0.0
    return y


def generate_chirp(cfg: Config) -> np.ndarray:
    """Chirp lineaire : frequence augmente de f0 a f1 sur toute la serie.
    Non-stationnarite continue (vs regime_switch discret)."""
    n = cfg.n_points_synth
    t = np.arange(n) * cfg.dt
    f0, f1 = 0.2, 0.8
    T = t[-1]
    # phase = integrale de 2pi (f0 + (f1-f0)*t/T) dt
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / T)
    return np.sin(phase).astype(np.float64)


def generate_lorenz_drift(cfg: Config) -> np.ndarray:
    """Lorenz avec rho qui derive lineairement de 24 (periodique) a 32 (chaotique+).
    Chaotique ET non-stationnaire : le systeme change de regime en continu."""
    n = cfg.n_points_synth + cfg.burn_in
    rho_start, rho_end = 24.0, 32.0
    state = np.array([1.0, 1.0, 1.0])
    out = np.empty((n, 3))
    for i in range(n):
        frac = i / (n - 1)
        rho_t = rho_start + (rho_end - rho_start) * frac
        k1 = _lorenz_rhs(state, cfg.sigma, rho_t, cfg.beta)
        k2 = _lorenz_rhs(state + 0.5 * cfg.dt * k1, cfg.sigma, rho_t, cfg.beta)
        k3 = _lorenz_rhs(state + 0.5 * cfg.dt * k2, cfg.sigma, rho_t, cfg.beta)
        k4 = _lorenz_rhs(state + cfg.dt * k3, cfg.sigma, rho_t, cfg.beta)
        state = state + (cfg.dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = state
    return out[cfg.burn_in:, 0]


def load_nyc_taxi(cfg: Config) -> np.ndarray:
    """NYC Taxi (Numenta NAB) : comptages toutes les 30 min, 10320 points (215 jours).
    Serie reelle, non-stationnaire : saison journaliere + hebdo + anomalies (Marathon,
    tempete de neige, jour de l'an). Source : github.com/numenta/NAB/.../nyc_taxi.csv.
    Renvoie les valeurs numeriques en float64, en log(1+x) pour comprimer la dynamique."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "nyc_taxi.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger NAB nyc_taxi.csv dans {path}")
    vals = []
    with path.open() as f:
        next(f)  # entete timestamp,value
        for line in f:
            _, v = line.strip().rsplit(",", 1)
            vals.append(float(v))
    return np.log1p(np.array(vals, dtype=np.float64))


def load_etth1_ot(cfg: Config) -> np.ndarray:
    """ETTh1 (Zhou 2021) - Oil Temperature horaire, benchmark forecasting standard.
    17420 points horaires, 2 ans. Source github.com/zhouhaoyi/ETDataset/ETT-small/ETTh1.csv.
    Renvoie la colonne OT (oil temperature), univariate, float64, pas de log transform."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "etth1.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger ETTh1.csv dans {path}")
    vals = []
    with path.open() as f:
        next(f)  # header
        for line in f:
            parts = line.strip().split(",")
            vals.append(float(parts[-1]))  # OT = derniere colonne
    return np.array(vals, dtype=np.float64)


def load_etth2_ot(cfg: Config) -> np.ndarray:
    """ETTh2 (Zhou 2021) - sœur de ETTh1, autre site. Colonne OT, pas de transform."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "etth2.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger ETTh2.csv dans {path}")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            vals.append(float(parts[-1]))
    return np.array(vals, dtype=np.float64)


def load_ettm1_ot(cfg: Config) -> np.ndarray:
    """ETTm1 (Zhou 2021) - meme site qu'ETTh1 mais pas de 15 min, plus volatile."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "ettm1.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger ETTm1.csv dans {path}")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            vals.append(float(parts[-1]))
    return np.array(vals, dtype=np.float64)


def load_sunspots(cfg: Config) -> np.ndarray:
    """SILSO monthly total sunspot number, 1749-aujourd'hui. Format CSV semi-colons:
    year;month;decimal_date;sunspot_number;std;n_obs;flag.
    Serie classique chaotique (cycle ~11 ans + irregularites). Normalisation /100."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "sunspots.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger sunspots.csv dans {path}")
    vals = []
    with path.open() as f:
        for line in f:
            parts = line.strip().split(";")
            if len(parts) >= 4:
                v = float(parts[3])
                if v >= 0:  # -1 = missing
                    vals.append(v)
    arr = np.array(vals, dtype=np.float64) / 100.0  # normalisation
    return arr


def load_nab_ambient_temp(cfg: Config) -> np.ndarray:
    """NAB ambient_temperature_system_failure (Numenta): 7267 pts horaires, capteur
    HVAC avec panne documentee. Non-stat reelle : drift + rupture. Z-score global."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "nab_ambient_temp.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger NAB ambient_temp dans {path}")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().rsplit(",", 1)
            if len(parts) == 2:
                vals.append(float(parts[1]))
    arr = np.array(vals, dtype=np.float64)
    return (arr - arr.mean()) / (arr.std() + 1e-8)


def load_nab_machine_temp(cfg: Config) -> np.ndarray:
    """NAB machine_temperature_system_failure (Numenta): 22695 pts a 5-min, moteur
    industriel avec drift de panne et 4 anomalies documentees. Z-score global."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "nab_machine_temp.csv"
    if not path.exists():
        raise FileNotFoundError(f"telecharger NAB machine_temp dans {path}")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().rsplit(",", 1)
            if len(parts) == 2:
                vals.append(float(parts[1]))
    arr = np.array(vals, dtype=np.float64)
    return (arr - arr.mean()) / (arr.std() + 1e-8)


def generate_mackey_glass(cfg: Config, tau: int = 17, beta: float = 0.2,
                           gamma: float = 0.1, n_pow: int = 10) -> np.ndarray:
    """Mackey-Glass dy/dt = beta*y(t-tau)/(1+y(t-tau)^n) - gamma*y(t), chaotique pour tau>16.8.
    Euler explicite (dt=1), benchmark classique en reservoir computing."""
    n_total = cfg.n_points + cfg.burn_in + tau + 1
    y = np.empty(n_total, dtype=np.float64)
    y[:tau + 1] = 1.2  # init standard
    for i in range(tau + 1, n_total):
        y[i] = y[i - 1] + beta * y[i - 1 - tau] / (1.0 + y[i - 1 - tau] ** n_pow) - gamma * y[i - 1]
    return y[cfg.burn_in + tau + 1:]


def get_series(cfg: Config) -> np.ndarray:
    """Renvoie une série 1-D (float64). Pour Lorenz, on prend la coord. x."""
    if cfg.task == "lorenz":
        return generate_lorenz(cfg)[:, 0]
    if cfg.task == "sinusoids":
        return generate_sinusoids(cfg)
    if cfg.task == "regime_switch":
        return generate_regime_switch(cfg)
    if cfg.task == "regime_switch_3":
        return generate_regime_switch_3(cfg)
    if cfg.task == "regime_switch_late":
        return generate_regime_switch_late(cfg)
    if cfg.task == "chirp":
        return generate_chirp(cfg)
    if cfg.task == "lorenz_drift":
        return generate_lorenz_drift(cfg)
    if cfg.task == "mackey_glass":
        return generate_mackey_glass(cfg)
    if cfg.task == "nyc_taxi":
        return load_nyc_taxi(cfg)
    if cfg.task == "etth1":
        return load_etth1_ot(cfg)
    if cfg.task == "etth2":
        return load_etth2_ot(cfg)
    if cfg.task == "ettm1":
        return load_ettm1_ot(cfg)
    if cfg.task == "sunspots":
        return load_sunspots(cfg)
    if cfg.task == "nab_ambient_temp":
        return load_nab_ambient_temp(cfg)
    if cfg.task == "nab_machine_temp":
        return load_nab_machine_temp(cfg)
    if cfg.task == "ecg_afib":
        return load_ecg_afib(cfg)
    if cfg.task == "uci_har":
        return load_uci_har(cfg)
    if cfg.task == "ecg_multipatho":
        return load_ecg_multipatho(cfg)
    raise ValueError(f"tâche inconnue : {cfg.task}")


def load_ecg_afib(cfg: Config) -> np.ndarray:
    """MIT-BIH afdb record 04015 (first 10 min @ 100 Hz = 60000 pts).

    Natural N (normal sinus) <-> AFib regime transitions, 6 switches in 10 min.
    Structured, recurrent non-stationarity: exactly what AURA's scope statement
    (§4.6) requires. Phase 20."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "ecg_afib_04015.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Run: python scripts/download_physionet_afib.py (missing {path})")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                vals.append(float(parts[1]))
    arr = np.array(vals, dtype=np.float64)
    return (arr - arr.mean()) / (arr.std() + 1e-8)


def load_uci_har(cfg: Config) -> np.ndarray:
    """UCI HAR (Human Activity Recognition, smartphone accelerometer @ 50 Hz).

    Phase 21. Concatenation of 6 activities from subject 1:
    WALKING -> SITTING -> WALKING_UPSTAIRS -> LAYING -> STANDING -> WALKING_DOWNSTAIRS.
    Abrupt regime switches between very different motion statistics. Uses
    total_acc_x (dominant axis for walking). ~15000-20000 pts."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "uci_har_subject1.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Run: python scripts/download_uci_har.py (missing {path})")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                vals.append(float(parts[1]))
    arr = np.array(vals, dtype=np.float64)
    return (arr - arr.mean()) / (arr.std() + 1e-8)


def load_ecg_multipatho(cfg: Config) -> np.ndarray:
    """Semi-synthetic multi-pathology ECG: 3 MIT-BIH Arrhythmia records with
    very different rhythms concatenated at controlled boundaries.

    Phase 22. Records: 100 (NSR), 207 (pacemaker + arrhythmia), 232 (atrial
    pacing). Each 3 min @ 100 Hz = 18000 pts, concat total ~54000 pts.
    Each segment z-normalized separately BEFORE concatenation to amplify the
    regime difference AURA needs (vs single-record afdb where pathologies
    share baseline). Phase 20 failed on afdb because N<->AFib transitions
    were too subtle; here the regime signature is unambiguous."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "ecg_multipatho.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Run: python scripts/download_ecg_multipatho.py (missing {path})")
    vals = []
    with path.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                vals.append(float(parts[1]))
    arr = np.array(vals, dtype=np.float64)
    # No re-normalization: per-segment z-scoring already applied at download.
    return arr


# ----------------------------------------------------------------------
# Split chronologique strict
# ----------------------------------------------------------------------

@dataclass
class Normalizer:
    mean: float
    std: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


@dataclass
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    normalizer: Normalizer


def chronological_split(series: np.ndarray, cfg: Config) -> Splits:
    """70/15/15 chronologique. Normalisation estimée uniquement sur train."""
    n = len(series)
    i_train = int(n * cfg.train_fraction)
    i_val = int(n * (cfg.train_fraction + cfg.val_fraction))
    train = series[:i_train].astype(np.float64)
    val = series[i_train:i_val].astype(np.float64)
    test = series[i_val:].astype(np.float64)
    normalizer = Normalizer(mean=float(train.mean()), std=float(train.std() + 1e-8))
    return Splits(
        train=normalizer.transform(train).astype(np.float32),
        val=normalizer.transform(val).astype(np.float32),
        test=normalizer.transform(test).astype(np.float32),
        normalizer=normalizer,
    )


# ----------------------------------------------------------------------
# Fenêtrage
# ----------------------------------------------------------------------

def make_windows(
    series: np.ndarray, window: int, stride: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Produit (X, Y) de formes (N, window, 1) et (N, window, 1).
    Y[i, t] = série[i*stride + t + 1] — cible décalée d'un pas, entraînement teacher-forcing.
    Appliquer SÉPARÉMENT à chaque segment du split pour éviter toute fuite (R1).
    """
    series = np.asarray(series, dtype=np.float32)
    n = len(series) - window
    if n <= 0:
        raise ValueError(f"segment trop court ({len(series)}) pour window={window}")
    idx = np.arange(0, n, stride)
    xs = np.stack([series[i : i + window] for i in idx])
    ys = np.stack([series[i + 1 : i + window + 1] for i in idx])
    X = torch.from_numpy(xs).unsqueeze(-1)
    Y = torch.from_numpy(ys).unsqueeze(-1)
    return X, Y


def make_loaders(
    splits: Splits, cfg: Config, shuffle_train: bool = True
) -> tuple[DataLoader, DataLoader, DataLoader]:
    Xtr, Ytr = make_windows(splits.train, cfg.window, cfg.stride)
    Xva, Yva = make_windows(splits.val, cfg.window, cfg.stride)
    Xte, Yte = make_windows(splits.test, cfg.window, cfg.stride)
    tr = DataLoader(TensorDataset(Xtr, Ytr), batch_size=cfg.batch_size, shuffle=shuffle_train)
    va = DataLoader(TensorDataset(Xva, Yva), batch_size=cfg.batch_size, shuffle=False)
    te = DataLoader(TensorDataset(Xte, Yte), batch_size=cfg.batch_size, shuffle=False)
    return tr, va, te
