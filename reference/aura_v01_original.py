"""
AURA v0.1 — Adaptive Unstable-Recurrent Architecture
====================================================

Prototype de recherche : prédiction univariée d'une série chaotique de Lorenz.

Important :
- Cette implémentation est une architecture expérimentale inspirée des systèmes
  dynamiques. Elle ne garantit pas un régime chaotique.
- Le contrôleur adapte le gain récurrent à partir d'une mesure de nouveauté
  disponible en ligne : la variation de l'entrée observée.
- L'évaluation principale est une prédiction à un pas avec historique observé
  (teacher forcing), et non une prévision autonome à long horizon.

Installation :
    pip install torch numpy matplotlib

Exécution :
    python aura_v01.py

Le script entraîne AURA et un GRU de référence, puis sauvegarde un graphique
dans aura_results.png.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# 1. Reproductibilité et configuration
# ---------------------------------------------------------------------

@dataclass
class Config:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Série de Lorenz
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    dt: float = 0.01
    burn_in: int = 2_000
    n_points: int = 14_000

    # Données
    window: int = 64
    train_fraction: float = 0.75
    batch_size: int = 128

    # Modèles
    hidden_size: int = 64
    alpha: float = 0.35          # vitesse de mise à jour de l'état
    memory_rate: float = 0.04    # vitesse de mise à jour de la mémoire lente
    initial_gain: float = 1.0
    gain_min: float = 0.5
    gain_max: float = 2.5
    controller_rate: float = 0.015
    novelty_reference: float = 0.15

    # Entraînement
    epochs: int = 30
    learning_rate: float = 1e-3
    grad_clip: float = 1.0


CFG = Config()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# 2. Générateur du système chaotique de Lorenz (Runge-Kutta ordre 4)
# ---------------------------------------------------------------------

def lorenz_derivative(state: np.ndarray, sigma: float, rho: float,
                      beta: float) -> np.ndarray:
    x, y, z = state
    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z,
    ], dtype=np.float64)


def generate_lorenz(cfg: Config) -> np.ndarray:
    state = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    values = []

    for _ in range(cfg.n_points + cfg.burn_in):
        k1 = lorenz_derivative(state, cfg.sigma, cfg.rho, cfg.beta)
        k2 = lorenz_derivative(
            state + 0.5 * cfg.dt * k1, cfg.sigma, cfg.rho, cfg.beta
        )
        k3 = lorenz_derivative(
            state + 0.5 * cfg.dt * k2, cfg.sigma, cfg.rho, cfg.beta
        )
        k4 = lorenz_derivative(
            state + cfg.dt * k3, cfg.sigma, cfg.rho, cfg.beta
        )
        state = state + (cfg.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        if len(values) >= cfg.burn_in:
            values.append(state.copy())
        elif len(values) == 0:
            # Le burn-in est géré par le compteur ci-dessous.
            pass

    # Refaire proprement la trajectoire en excluant le transitoire.
    state = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    trajectory = np.empty((cfg.n_points + cfg.burn_in, 3), dtype=np.float64)
    for i in range(len(trajectory)):
        k1 = lorenz_derivative(state, cfg.sigma, cfg.rho, cfg.beta)
        k2 = lorenz_derivative(state + 0.5 * cfg.dt * k1,
                               cfg.sigma, cfg.rho, cfg.beta)
        k3 = lorenz_derivative(state + 0.5 * cfg.dt * k2,
                               cfg.sigma, cfg.rho, cfg.beta)
        k4 = lorenz_derivative(state + cfg.dt * k3,
                               cfg.sigma, cfg.rho, cfg.beta)
        state = state + (cfg.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        trajectory[i] = state

    return trajectory[cfg.burn_in:]


# ---------------------------------------------------------------------
# 3. Préparation des fenêtres temporelles
# ---------------------------------------------------------------------

def make_windows(series: np.ndarray, window: int):
    xs, ys = [], []
    for i in range(len(series) - window):
        xs.append(series[i:i + window])
        ys.append(series[i + 1:i + window + 1])
    x = torch.tensor(np.asarray(xs), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.asarray(ys), dtype=torch.float32).unsqueeze(-1)
    return x, y


# ---------------------------------------------------------------------
# 4. AURA : état récurrent + mémoire lente + contrôleur de gain
# ---------------------------------------------------------------------

class AURA(nn.Module):
    """
    AURA v0.1.

    Le contrôleur observe la nouveauté de l'entrée (variation absolue).
    Il augmente ou réduit doucement le gain récurrent, dans des bornes fixées.

    La mémoire lente est une trace exponentiellement lissée de l'état rapide.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        alpha: float = 0.35,
        memory_rate: float = 0.04,
        initial_gain: float = 1.0,
        gain_min: float = 0.5,
        gain_max: float = 2.5,
        controller_rate: float = 0.015,
        novelty_reference: float = 0.15,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.memory_rate = memory_rate
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.controller_rate = controller_rate
        self.novelty_reference = novelty_reference
        self.initial_gain = initial_gain

        self.input_projection = nn.Linear(input_size, hidden_size)
        self.recurrent_projection = nn.Linear(hidden_size, hidden_size,
                                               bias=False)
        self.memory_projection = nn.Linear(hidden_size, hidden_size,
                                           bias=False)
        self.readout = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, input_size),
        )

        # Initialisation orthogonale pour contrôler le comportement initial.
        nn.init.orthogonal_(self.recurrent_projection.weight)
        nn.init.xavier_uniform_(self.input_projection.weight)

    def forward(self, sequence: torch.Tensor, return_dynamics: bool = False):
        """
        sequence : [batch, temps, input_size]
        Retour : prédictions [batch, temps, input_size]
        """
        batch_size, seq_len, _ = sequence.shape
        device = sequence.device

        fast_state = torch.zeros(batch_size, self.hidden_size, device=device)
        slow_memory = torch.zeros_like(fast_state)
        gain = torch.full(
            (batch_size, 1), self.initial_gain, device=device
        )

        previous_input = sequence[:, 0, :]
        predictions = []
        gains = []
        novelty_values = []

        for t in range(seq_len):
            current_input = sequence[:, t, :]

            # Mesure de nouveauté disponible en ligne.
            novelty = torch.mean(
                torch.abs(current_input - previous_input), dim=-1, keepdim=True
            )

            # Contrôle adaptatif du gain. Le contrôleur n'est pas entraîné
            # par gradient dans cette première version.
            gain = gain + self.controller_rate * (
                novelty - self.novelty_reference
            )
            gain = torch.clamp(gain, self.gain_min, self.gain_max)

            recurrent = self.recurrent_projection(fast_state)
            incoming = self.input_projection(current_input)
            memory_signal = self.memory_projection(slow_memory)

            candidate = torch.tanh(
                gain * recurrent + incoming + memory_signal
            )

            fast_state = (
                (1.0 - self.alpha) * fast_state + self.alpha * candidate
            )

            # Mémoire lente : trace à long terme de l'état rapide.
            slow_memory = (
                (1.0 - self.memory_rate) * slow_memory
                + self.memory_rate * fast_state
            )

            prediction = self.readout(
                torch.cat([fast_state, slow_memory], dim=-1)
            )
            predictions.append(prediction)
            gains.append(gain)
            novelty_values.append(novelty)

            previous_input = current_input

        predictions = torch.stack(predictions, dim=1)

        if return_dynamics:
            diagnostics = {
                "gain": torch.stack(gains, dim=1),
                "novelty": torch.stack(novelty_values, dim=1),
            }
            return predictions, diagnostics

        return predictions


# ---------------------------------------------------------------------
# 5. Modèle de référence : GRU
# ---------------------------------------------------------------------

class GRUBaseline(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, input_size)

    def forward(self, sequence: torch.Tensor):
        states, _ = self.gru(sequence)
        return self.readout(states)


# ---------------------------------------------------------------------
# 6. Entraînement et évaluation
# ---------------------------------------------------------------------

def train_model(model, train_loader, val_loader, cfg: Config, name: str):
    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()

    history = {"train": [], "validation": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = loss_fn(prediction, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(cfg.device)
                yb = yb.to(cfg.device)
                val_losses.append(loss_fn(model(xb), yb).item())

        train_mean = float(np.mean(train_losses))
        val_mean = float(np.mean(val_losses))
        history["train"].append(train_mean)
        history["validation"].append(val_mean)

        print(
            f"{name:>8s} | époque {epoch:02d}/{cfg.epochs} "
            f"| train={train_mean:.6f} | val={val_mean:.6f}"
        )

    return model, history


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    outputs = []
    loader = DataLoader(TensorDataset(x), batch_size=256, shuffle=False)
    for (xb,) in loader:
        outputs.append(model(xb.to(device)).cpu())
    return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------
# 7. Programme principal
# ---------------------------------------------------------------------

def main():
    set_seed(CFG.seed)
    print(f"Appareil utilisé : {CFG.device}")

    # Génération et normalisation de la coordonnée x de Lorenz.
    trajectory = generate_lorenz(CFG)
    raw_series = trajectory[:, 0].astype(np.float32)

    split = int(len(raw_series) * CFG.train_fraction)
    mean = raw_series[:split].mean()
    std = raw_series[:split].std() + 1e-8
    normalized = (raw_series - mean) / std

    # Les fenêtres ne traversent pas la frontière train/validation.
    x_train, y_train = make_windows(normalized[:split], CFG.window)
    x_val, y_val = make_windows(normalized[split:], CFG.window)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=CFG.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=CFG.batch_size,
        shuffle=False,
    )

    aura = AURA(
        hidden_size=CFG.hidden_size,
        alpha=CFG.alpha,
        memory_rate=CFG.memory_rate,
        initial_gain=CFG.initial_gain,
        gain_min=CFG.gain_min,
        gain_max=CFG.gain_max,
        controller_rate=CFG.controller_rate,
        novelty_reference=CFG.novelty_reference,
    )

    gru = GRUBaseline(hidden_size=CFG.hidden_size)

    print("\n=== Entraînement AURA ===")
    aura, aura_history = train_model(
        aura, train_loader, val_loader, CFG, "AURA"
    )

    print("\n=== Entraînement GRU de référence ===")
    gru, gru_history = train_model(
        gru, train_loader, val_loader, CFG, "GRU"
    )

    # Prédictions sur quelques fenêtres de validation.
    sample_x = x_val[:8]
    sample_y = y_val[:8]
    aura_pred = predict(aura, sample_x, CFG.device)
    gru_pred = predict(gru, sample_x, CFG.device)

    aura_mse = torch.mean((aura_pred - sample_y) ** 2).item()
    gru_mse = torch.mean((gru_pred - sample_y) ** 2).item()

    print("\n=== Résultats de validation (MSE normalisée) ===")
    print(f"AURA : {aura_mse:.6f}")
    print(f"GRU  : {gru_mse:.6f}")
    print("Ces résultats sont indicatifs : répéter avec plusieurs graines.")

    # Diagnostic du gain adaptatif.
    aura.eval()
    with torch.no_grad():
        _, diagnostics = aura(
            sample_x.to(CFG.device), return_dynamics=True
        )
    gain_values = diagnostics["gain"].cpu().numpy().reshape(-1)

    print("\n=== Diagnostic AURA ===")
    print(f"Gain moyen : {gain_values.mean():.4f}")
    print(f"Gain min   : {gain_values.min():.4f}")
    print(f"Gain max   : {gain_values.max():.4f}")

    # Visualisations.
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    axes[0, 0].plot(aura_history["train"], label="AURA train")
    axes[0, 0].plot(aura_history["validation"], label="AURA validation")
    axes[0, 0].set_title("AURA — évolution de la perte")
    axes[0, 0].set_xlabel("Époque")
    axes[0, 0].set_ylabel("MSE")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(gru_history["train"], label="GRU train")
    axes[0, 1].plot(gru_history["validation"], label="GRU validation")
    axes[0, 1].set_title("GRU — évolution de la perte")
    axes[0, 1].set_xlabel("Époque")
    axes[0, 1].set_ylabel("MSE")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    t = np.arange(CFG.window)
    axes[1, 0].plot(t, sample_y[0, :, 0].numpy(), label="Valeur réelle")
    axes[1, 0].plot(t, aura_pred[0, :, 0].numpy(), label="AURA")
    axes[1, 0].plot(t, gru_pred[0, :, 0].numpy(), label="GRU", alpha=0.8)
    axes[1, 0].set_title("Prédiction à un pas sur une fenêtre")
    axes[1, 0].set_xlabel("Pas temporel")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(gain_values)
    axes[1, 1].set_title("Évolution du gain adaptatif d'AURA")
    axes[1, 1].set_xlabel("Pas temporel (fenêtres concaténées)")
    axes[1, 1].set_ylabel("Gain")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("aura_results.png", dpi=160)
    print("\nGraphique sauvegardé : aura_results.png")

    torch.save(
        {
            "aura_state_dict": aura.state_dict(),
            "gru_state_dict": gru.state_dict(),
            "config": CFG.__dict__,
            "normalization_mean": float(mean),
            "normalization_std": float(std),
        },
        "aura_v01_checkpoint.pt",
    )
    print("Modèles sauvegardés : aura_v01_checkpoint.pt")


if __name__ == "__main__":
    main()
