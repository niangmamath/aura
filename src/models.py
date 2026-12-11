"""Modèles : baselines + AURA modulaire.

Baselines :
- Persistence  : ŷ(t+1) = x(t). Zéro paramètre. Ancre indispensable.
- MLPWindow    : MLP sur fenêtre aplatie, prédit le dernier pas (ré-utilisé en one-step).
- VanillaRNN   : nn.RNN tanh.
- GRUBaseline  : nn.GRU.
- ESN          : Echo State Network (reservoir computing, lecture linéaire entraînable).

AURA corrigé (B2) : le contrôleur n'entre jamais dans le graphe autograd.
Variantes de contrôleur (H1 / étape C du cahier) :
- "fixed"   : gain constant = initial_gain.
- "novelty" : gain pointé par |x(t)-x(t-1)| - novelty_reference (règle d'origine).
- "error"   : gain pointé par |ŷ(t)-x(t)| - error_reference (erreur online).
- "hybrid"  : moyenne des deux.

Rayon spectral du W récurrent re-échelonné à spectral_scale après init orthogonale :
la norme opérateur d'une matrice orthogonale est 1 ; rayon spectral aussi 1.
Multiplier par ρ<1 borne la dérivée locale de tanh(ρWh)·ρW et donne une marge
de contraction (Lyapunov linéaire local ≤ log(ρ)).

use_slow_memory=False retire la trace lente (ablation H3).
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .config import Config, ControllerKind


# ----------------------------------------------------------------------
# Compteur de paramètres (règle R4 — à rapporter pour chaque modèle)
# ----------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------

class Persistence(nn.Module):
    """ŷ(t+1) = x(t). Aucune mémoire, aucun paramètre entraînable."""

    def __init__(self, input_size: int = 1):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(0), requires_grad=False)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return sequence  # cible décalée gérée côté loss


class MLPWindow(nn.Module):
    """MLP sur fenêtre. Prédit un unique prochain pas et le diffuse sur la fenêtre
    pour rester compatible avec la MSE séquentielle (comparaison équitable sans
    donner au MLP d'information temporelle pas-à-pas)."""

    def __init__(self, window: int, hidden_size: int = 64, input_size: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window * input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        b, t, d = sequence.shape
        flat = sequence.reshape(b, t * d)
        y = self.net(flat).unsqueeze(1).expand(b, t, d)
        return y


class VanillaRNN(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, nonlinearity="tanh", batch_first=True)
        self.readout = nn.Linear(hidden_size, input_size)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(sequence)
        return self.readout(h)


class GRUBaseline(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, input_size)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(sequence)
        return self.readout(h)


class ESN(nn.Module):
    """Echo State Network — réservoir fixe, lecture linéaire entraînable.
    Réglage ρ<1 assure l'echo-state property (marge contractive)."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 256,
        spectral_radius: float = 0.9,
        leak: float = 0.3,
        input_scale: float = 1.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.leak = leak
        W_in = (torch.rand(hidden_size, input_size) * 2 - 1) * input_scale
        W = torch.randn(hidden_size, hidden_size)
        with torch.no_grad():
            # rayon spectral approché par puissance itérée
            v = torch.randn(hidden_size)
            for _ in range(50):
                v = W @ v
                v = v / (v.norm() + 1e-12)
            rho = (W @ v).norm().item() / (v.norm().item() + 1e-12)
            W = W * (spectral_radius / (rho + 1e-12))
        self.register_buffer("W_in", W_in)
        self.register_buffer("W", W)
        self.readout = nn.Linear(hidden_size, input_size)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        b, t, d = sequence.shape
        h = torch.zeros(b, self.hidden_size, device=sequence.device)
        outputs = []
        for step in range(t):
            x = sequence[:, step, :]
            pre = x @ self.W_in.T + h @ self.W.T
            h = (1 - self.leak) * h + self.leak * torch.tanh(pre)
            outputs.append(self.readout(h))
        return torch.stack(outputs, dim=1)


# ----------------------------------------------------------------------
# AURA
# ----------------------------------------------------------------------

def _rescale_spectral_radius(W: torch.Tensor, target: float) -> torch.Tensor:
    """Renvoie W * target / rho(W), rho estimé par itération."""
    with torch.no_grad():
        n = W.shape[0]
        v = torch.randn(n, device=W.device)
        for _ in range(100):
            v = W @ v
            nrm = v.norm()
            if nrm < 1e-12:
                break
            v = v / nrm
        rho = (W @ v).norm().item() / (v.norm().item() + 1e-12)
        if rho < 1e-12:
            return W.clone()
        return W * (target / rho)


class AURA(nn.Module):
    """AURA modulaire.

    Équation :
        novelty_t = mean|x_t - x_{t-1}|
        err_t     = mean|ŷ_t - x_t|            (contrôleur "error"/"hybrid", détaché)
        signal_t  = selon `controller`
        g_t       = clamp( g_{t-1} + η (signal_t - référence),  [g_min, g_max] )   DÉTACHÉ
        a_t       = tanh( g_t · W h_{t-1} + U x_t + V m_{t-1} )
        h_t       = (1-α) h_{t-1} + α a_t
        m_t       = (1-β) m_{t-1} + β h_t                      (si use_slow_memory)
        ŷ_t       = readout([h_t, m_t])                        (ou h_t seul)

    Le contrôleur ne contribue PAS au gradient (B2 corrigé via .detach()).
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        alpha: float = 0.35,
        use_slow_memory: bool = True,
        memory_rate: float = 0.04,
        controller: ControllerKind = "novelty",
        initial_gain: float = 1.0,
        gain_min: float = 0.5,
        gain_max: float = 2.5,
        controller_rate: float = 0.015,
        novelty_reference: float = 0.15,
        error_reference: float = 0.05,
        spectral_scale: float = 0.95,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.use_slow_memory = use_slow_memory
        self.memory_rate = memory_rate
        self.controller = controller
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.controller_rate = controller_rate
        self.novelty_reference = novelty_reference
        self.error_reference = error_reference
        self.initial_gain = initial_gain

        self.input_projection = nn.Linear(input_size, hidden_size)
        self.recurrent_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        if use_slow_memory:
            self.memory_projection = nn.Linear(hidden_size, hidden_size, bias=False)
            self.readout = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, input_size),
            )
        else:
            self.memory_projection = None
            self.readout = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, input_size),
            )

        nn.init.orthogonal_(self.recurrent_projection.weight)
        # Rescale pour cibler un rayon spectral donné (contrôle de la dynamique)
        with torch.no_grad():
            W = self.recurrent_projection.weight.data
            self.recurrent_projection.weight.data = _rescale_spectral_radius(W, spectral_scale)
        nn.init.xavier_uniform_(self.input_projection.weight)

    # ----- contrôleur (hors autograd) --------------------------------

    def _update_gain(
        self,
        gain: torch.Tensor,
        novelty: torch.Tensor,
        error: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.controller == "fixed":
            return gain  # inchangé
        if self.controller == "novelty":
            signal = novelty - self.novelty_reference
        elif self.controller == "error":
            assert error is not None
            signal = error - self.error_reference
        elif self.controller == "hybrid":
            assert error is not None
            signal = 0.5 * (novelty - self.novelty_reference) + 0.5 * (error - self.error_reference)
        else:
            raise ValueError(self.controller)
        new_gain = gain + self.controller_rate * signal
        return torch.clamp(new_gain, self.gain_min, self.gain_max).detach()

    # ----- forward ----------------------------------------------------

    def forward(
        self,
        sequence: torch.Tensor,
        return_dynamics: bool = False,
        initial_state: torch.Tensor | None = None,
    ):
        """sequence : [B, T, D]. Renvoie prédictions [B, T, D]."""
        b, t, _ = sequence.shape
        device = sequence.device

        h = (
            torch.zeros(b, self.hidden_size, device=device)
            if initial_state is None
            else initial_state
        )
        m = torch.zeros_like(h) if self.use_slow_memory else None
        gain = torch.full((b, 1), float(self.initial_gain), device=device)

        prev_input = sequence[:, 0, :]
        prev_pred = prev_input.detach()
        preds, gains, novelties, errors, hnorms, sats = [], [], [], [], [], []

        for step in range(t):
            x = sequence[:, step, :]

            # Mesures de contrôle — toutes détachées
            with torch.no_grad():
                novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True).detach()
                error = (prev_pred - x).abs().mean(dim=-1, keepdim=True).detach()

            gain = self._update_gain(gain, novelty, error)

            rec = self.recurrent_projection(h)
            inp = self.input_projection(x)
            if self.use_slow_memory:
                mem = self.memory_projection(m)
                pre = gain * rec + inp + mem
            else:
                pre = gain * rec + inp
            a = torch.tanh(pre)
            h = (1.0 - self.alpha) * h + self.alpha * a

            if self.use_slow_memory:
                m = (1.0 - self.memory_rate) * m + self.memory_rate * h
                y = self.readout(torch.cat([h, m], dim=-1))
            else:
                y = self.readout(h)

            preds.append(y)
            if return_dynamics:
                with torch.no_grad():
                    gains.append(gain.clone())
                    novelties.append(novelty)
                    errors.append(error)
                    hnorms.append(h.norm(dim=-1, keepdim=True))
                    sats.append((a.abs() > 0.99).float().mean(dim=-1, keepdim=True))

            prev_input = x
            prev_pred = y.detach()

        preds = torch.stack(preds, dim=1)
        if return_dynamics:
            diag = {
                "gain": torch.stack(gains, dim=1),
                "novelty": torch.stack(novelties, dim=1),
                "error": torch.stack(errors, dim=1),
                "state_norm": torch.stack(hnorms, dim=1),
                "tanh_saturation": torch.stack(sats, dim=1),
            }
            return preds, diag
        return preds


# ----------------------------------------------------------------------
# AURA v0.2 — Phase 5 B.2
# ----------------------------------------------------------------------
# Changements vs v0.1 :
# 1. alpha=1.0 par défaut : h = tanh(pre), pas de mix convexe qui amortit.
# 2. gain_max=4 (au lieu de 2.5).
# 3. spectral_scale=1.1 : rho(W) > 1 pour autoriser lambda_max > 0.
# 4. Deux nouveaux contrôleurs :
#    - "entropy"     : volatilité sortie |y_t - y_{t-1}| (proxy entropie en régression)
#    - "uncertainty" : tête log-sigma apprise, gain piloté par log-sigma
# Le reste (détachement du gain, slow memory optionnelle) est identique.

class AURAv2(nn.Module):
    """AURA v0.2 — rebuild pour autoriser lambda_max > 0.

    pre_t = gain_t * (W h_{t-1}) + U x_t [+ V m_{t-1}]
    h_t   = tanh(pre_t)                       (alpha=1 : pas de mix convexe)
    m_t   = (1-beta) m_{t-1} + beta h_t       (si use_slow_memory)
    y_t, [log_sigma_t] = readout(...)

    Contrôleurs supplémentaires :
      entropy     : signal = |y_{t-1} - y_{t-2}|  (volatilité)
      uncertainty : signal = log_sigma_{t-1}       (tête probabiliste)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        alpha: float = 1.0,
        use_slow_memory: bool = True,
        memory_rate: float = 0.04,
        controller: ControllerKind = "novelty",
        initial_gain: float = 1.2,
        gain_min: float = 0.5,
        gain_max: float = 4.0,
        controller_rate: float = 0.02,
        novelty_reference: float = 0.15,
        error_reference: float = 0.05,
        entropy_reference: float = 0.05,
        uncertainty_reference: float = 0.1,
        ratio_reference: float = 1.0,
        ratio_eps: float = 0.01,
        random_scale: float = 0.05,
        spectral_scale: float = 1.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.use_slow_memory = use_slow_memory
        self.memory_rate = memory_rate
        self.controller = controller
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.controller_rate = controller_rate
        self.novelty_reference = novelty_reference
        self.error_reference = error_reference
        self.entropy_reference = entropy_reference
        self.uncertainty_reference = uncertainty_reference
        self.ratio_reference = ratio_reference
        self.ratio_eps = ratio_eps
        self.random_scale = random_scale
        self.initial_gain = initial_gain
        self.spectral_scale = spectral_scale
        self.probabilistic = (controller == "uncertainty")

        self.input_projection = nn.Linear(input_size, hidden_size)
        self.recurrent_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        if use_slow_memory:
            self.memory_projection = nn.Linear(hidden_size, hidden_size, bias=False)
            readout_in = hidden_size * 2
        else:
            self.memory_projection = None
            readout_in = hidden_size

        self.readout = nn.Sequential(
            nn.Linear(readout_in, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, input_size),
        )
        if self.probabilistic:
            # tête log-sigma séparée, prédit log-variance par dim
            self.log_sigma_head = nn.Sequential(
                nn.Linear(readout_in, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, input_size),
            )
        else:
            self.log_sigma_head = None

        nn.init.orthogonal_(self.recurrent_projection.weight)
        with torch.no_grad():
            W = self.recurrent_projection.weight.data
            self.recurrent_projection.weight.data = _rescale_spectral_radius(W, spectral_scale)
        nn.init.xavier_uniform_(self.input_projection.weight)

    def _update_gain(self, gain, novelty, error, out_vol, log_sigma):
        if self.controller == "fixed":
            return gain
        if self.controller == "novelty":
            signal = novelty - self.novelty_reference
        elif self.controller == "error":
            signal = error - self.error_reference
        elif self.controller == "hybrid":
            signal = 0.5 * (novelty - self.novelty_reference) + 0.5 * (error - self.error_reference)
        elif self.controller == "entropy":
            signal = out_vol - self.entropy_reference
        elif self.controller == "uncertainty":
            signal = log_sigma - self.uncertainty_reference
        elif self.controller == "ratio":
            # Autoregule : baisse le gain quand out_vol > in_vol (sur-chaos),
            # le monte quand out_vol < in_vol (sous-signal).
            # novelty = in_vol, out_vol = volatilite sortie.
            ratio = out_vol / (novelty + self.ratio_eps)
            signal = self.ratio_reference - ratio
        elif self.controller == "random":
            # Ablation causale : signal aleatoire, sans info.
            # Test si "gain bouge" >= "gain suit un signal informatif".
            signal = torch.randn_like(gain) * self.random_scale
        else:
            raise ValueError(self.controller)
        new_gain = gain + self.controller_rate * signal
        return torch.clamp(new_gain, self.gain_min, self.gain_max).detach()

    def forward(self, sequence, return_dynamics=False, initial_state=None, return_log_sigma=False):
        b, t, _ = sequence.shape
        device = sequence.device
        h = torch.zeros(b, self.hidden_size, device=device) if initial_state is None else initial_state
        m = torch.zeros_like(h) if self.use_slow_memory else None
        gain = torch.full((b, 1), float(self.initial_gain), device=device)

        prev_input = sequence[:, 0, :]
        prev_pred = prev_input.detach()
        prev_prev_pred = prev_input.detach()
        prev_log_sigma = torch.zeros(b, 1, device=device)

        preds, log_sigmas = [], []
        gains, novelties, errors, hnorms, sats = [], [], [], [], []

        for step in range(t):
            x = sequence[:, step, :]
            with torch.no_grad():
                novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True).detach()
                error = (prev_pred - x).abs().mean(dim=-1, keepdim=True).detach()
                out_vol = (prev_pred - prev_prev_pred).abs().mean(dim=-1, keepdim=True).detach()
            gain = self._update_gain(gain, novelty, error, out_vol, prev_log_sigma)

            rec = self.recurrent_projection(h)
            inp = self.input_projection(x)
            if self.use_slow_memory:
                mem = self.memory_projection(m)
                pre = gain * rec + inp + mem
            else:
                pre = gain * rec + inp
            a = torch.tanh(pre)
            if self.alpha >= 0.999:
                h = a
            else:
                h = (1.0 - self.alpha) * h + self.alpha * a

            if self.use_slow_memory:
                m = (1.0 - self.memory_rate) * m + self.memory_rate * h
                feat = torch.cat([h, m], dim=-1)
            else:
                feat = h
            y = self.readout(feat)
            if self.probabilistic:
                ls = self.log_sigma_head(feat)
                log_sigmas.append(ls)
                prev_log_sigma = ls.detach().mean(dim=-1, keepdim=True)

            preds.append(y)
            if return_dynamics:
                with torch.no_grad():
                    gains.append(gain.clone())
                    novelties.append(novelty)
                    errors.append(error)
                    hnorms.append(h.norm(dim=-1, keepdim=True))
                    sats.append((a.abs() > 0.99).float().mean(dim=-1, keepdim=True))

            prev_prev_pred = prev_pred
            prev_input = x
            prev_pred = y.detach()

        preds = torch.stack(preds, dim=1)
        if self.probabilistic and return_log_sigma:
            log_sigmas = torch.stack(log_sigmas, dim=1)
            if return_dynamics:
                diag = {
                    "gain": torch.stack(gains, dim=1),
                    "novelty": torch.stack(novelties, dim=1),
                    "error": torch.stack(errors, dim=1),
                    "state_norm": torch.stack(hnorms, dim=1),
                    "tanh_saturation": torch.stack(sats, dim=1),
                }
                return preds, log_sigmas, diag
            return preds, log_sigmas
        if return_dynamics:
            diag = {
                "gain": torch.stack(gains, dim=1),
                "novelty": torch.stack(novelties, dim=1),
                "error": torch.stack(errors, dim=1),
                "state_norm": torch.stack(hnorms, dim=1),
                "tanh_saturation": torch.stack(sats, dim=1),
            }
            return preds, diag
        return preds


# ----------------------------------------------------------------------
# Fabrique
# ----------------------------------------------------------------------

def build_model(name: str, cfg: Config) -> nn.Module:
    name = name.lower()
    if name == "persistence":
        return Persistence()
    if name == "mlp":
        return MLPWindow(window=cfg.window, hidden_size=cfg.hidden_size)
    if name == "rnn":
        return VanillaRNN(hidden_size=cfg.hidden_size)
    if name == "gru":
        return GRUBaseline(hidden_size=cfg.hidden_size)
    if name == "esn":
        return ESN(hidden_size=max(cfg.hidden_size * 4, 128))
    if name == "aura":
        return AURA(
            hidden_size=cfg.hidden_size,
            alpha=cfg.alpha,
            use_slow_memory=cfg.use_slow_memory,
            memory_rate=cfg.memory_rate,
            controller=cfg.controller,
            initial_gain=cfg.initial_gain,
            gain_min=cfg.gain_min,
            gain_max=cfg.gain_max,
            controller_rate=cfg.controller_rate,
            novelty_reference=cfg.novelty_reference,
            error_reference=cfg.error_reference,
            spectral_scale=cfg.spectral_scale,
        )
    if name == "aura_v2":
        return AURAv2(
            hidden_size=cfg.hidden_size,
            alpha=cfg.v2_alpha,
            use_slow_memory=cfg.use_slow_memory,
            memory_rate=cfg.memory_rate,
            controller=cfg.controller,
            initial_gain=cfg.v2_initial_gain,
            gain_min=cfg.v2_gain_min,
            gain_max=cfg.v2_gain_max,
            controller_rate=cfg.v2_controller_rate,
            novelty_reference=cfg.novelty_reference,
            error_reference=cfg.error_reference,
            entropy_reference=cfg.v2_entropy_reference,
            uncertainty_reference=cfg.v2_uncertainty_reference,
            ratio_reference=cfg.v2_ratio_reference,
            ratio_eps=cfg.v2_ratio_eps,
            random_scale=cfg.v2_random_scale,
            spectral_scale=cfg.v2_spectral_scale,
        )
    raise ValueError(f"modèle inconnu : {name}")
