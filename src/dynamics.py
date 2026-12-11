"""Diagnostics dynamiques — étape D du cahier.

Fonctions :
- state_statistics       : moyenne de la norme d'état, taux de saturation tanh, gain moyen.
- perturbation_sensitivity : écart ||h(t)-h'(t)|| entre deux trajectoires perturbées.
- lyapunov_two_trajectory : estimation du plus grand exposant de Lyapunov
                            par la méthode « two-trajectory » (Benettin), rigoureuse :
                            on perturbe l'état caché par ε, on laisse évoluer T pas,
                            on mesure l'amplification, on renormalise, on répète.
                            λ ≈ (1/(T·dt)) · <log(d_t/ε)>.

Ces mesures permettent de refuser l'étiquette « chaotique » quand λ ≤ 0,
et de caractériser le régime effectif du modèle (contractif, critique, expansif).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .models import AURA, AURAv2


@torch.no_grad()
def state_statistics(model: AURA, sequence: torch.Tensor, device: str) -> dict:
    """Collecte les diagnostics internes d'AURA sur une séquence d'exemple."""
    model.eval()
    sequence = sequence.to(device)
    _, diag = model(sequence, return_dynamics=True)
    return {
        "gain_mean": diag["gain"].mean().item(),
        "gain_min": diag["gain"].min().item(),
        "gain_max": diag["gain"].max().item(),
        "state_norm_mean": diag["state_norm"].mean().item(),
        "state_norm_max": diag["state_norm"].max().item(),
        "tanh_saturation_mean": diag["tanh_saturation"].mean().item(),
        "novelty_mean": diag["novelty"].mean().item(),
        "error_mean": diag["error"].mean().item(),
    }


@torch.no_grad()
def perturbation_sensitivity(
    model: AURA,
    sequence: torch.Tensor,     # [1, T, 1]
    epsilon: float = 1e-4,
    device: str = "cpu",
) -> np.ndarray:
    """Exécute deux forwards avec états cachés initiaux distants de ε.
    Retourne la distance ||h(t) - h'(t)|| à chaque pas t."""
    model.eval()
    sequence = sequence.to(device)
    b, t, _ = sequence.shape
    assert b == 1
    hidden = model.hidden_size

    h0 = torch.zeros(1, hidden, device=device)
    direction = torch.randn(1, hidden, device=device)
    direction = direction / direction.norm()
    h0_pert = h0 + epsilon * direction

    distances = np.empty(t, dtype=np.float64)
    # On ré-implémente la boucle pour conserver deux états parallèles
    for init_state, out in (("ref", None), ("per", None)):
        pass  # (indicatif — on fait les deux passes ci-dessous)

    def run(h_init):
        states = []
        h = h_init.clone()
        m = torch.zeros_like(h) if model.use_slow_memory else None
        gain = torch.full((1, 1), float(model.initial_gain), device=device)
        prev_input = sequence[:, 0, :]
        prev_pred = prev_input.clone()
        for step in range(t):
            x = sequence[:, step, :]
            novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True)
            error = (prev_pred - x).abs().mean(dim=-1, keepdim=True)
            gain = model._update_gain(gain, novelty, error)
            rec = model.recurrent_projection(h)
            inp = model.input_projection(x)
            if model.use_slow_memory:
                mem = model.memory_projection(m)
                pre = gain * rec + inp + mem
            else:
                pre = gain * rec + inp
            a = torch.tanh(pre)
            h = (1.0 - model.alpha) * h + model.alpha * a
            if model.use_slow_memory:
                m = (1.0 - model.memory_rate) * m + model.memory_rate * h
                y = model.readout(torch.cat([h, m], dim=-1))
            else:
                y = model.readout(h)
            states.append(h.clone())
            prev_input = x
            prev_pred = y
        return torch.stack(states, dim=0)  # [T, 1, H]

    H_ref = run(h0)
    H_per = run(h0_pert)
    diff = (H_ref - H_per).squeeze(1).norm(dim=-1).cpu().numpy()
    return diff


@torch.no_grad()
def lyapunov_two_trajectory(
    model: AURA,
    sequence: torch.Tensor,     # [1, T, 1] — pilote d'entrée commun
    epsilon: float = 1e-6,
    renorm_every: int = 20,
    device: str = "cpu",
) -> float:
    """Estime λ_max par la méthode de Benettin à deux trajectoires.

    On fait tourner deux copies de la dynamique interne pilotées par la même
    entrée x_t, l'une avec état initial h0, l'autre avec h0 + ε·u. Toutes les
    `renorm_every` étapes, on mesure le rapport d'amplification d_k / ε, on
    accumule log(d_k/ε), puis on renormalise la perturbation à ε.

    λ_max ≈ Σ log(d_k/ε)  /  (K · renorm_every)
    (en « par pas » ; multiplier par 1/dt si besoin d'un taux physique.)

    Convention : λ > 0 → sensibilité aux conditions initiales (indice de chaos).
                 λ ≤ 0 → régime contractif / stable.
    """
    model.eval()
    sequence = sequence.to(device)
    b, T, _ = sequence.shape
    assert b == 1
    hidden = model.hidden_size

    h_ref = torch.zeros(1, hidden, device=device)
    direction = torch.randn(1, hidden, device=device)
    direction = direction / direction.norm()
    h_per = h_ref + epsilon * direction

    m_ref = torch.zeros_like(h_ref) if model.use_slow_memory else None
    m_per = torch.zeros_like(h_per) if model.use_slow_memory else None
    gain_ref = torch.full((1, 1), float(model.initial_gain), device=device)
    gain_per = gain_ref.clone()
    prev_input = sequence[:, 0, :]
    prev_pred_ref = prev_input.clone()
    prev_pred_per = prev_input.clone()

    log_amplifications = []

    for step in range(T):
        x = sequence[:, step, :]
        for which in range(2):
            if which == 0:
                h, m, gain, pprev = h_ref, m_ref, gain_ref, prev_pred_ref
            else:
                h, m, gain, pprev = h_per, m_per, gain_per, prev_pred_per

            novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True)
            error = (pprev - x).abs().mean(dim=-1, keepdim=True)
            gain = model._update_gain(gain, novelty, error)
            rec = model.recurrent_projection(h)
            inp = model.input_projection(x)
            if model.use_slow_memory:
                mem = model.memory_projection(m)
                pre = gain * rec + inp + mem
            else:
                pre = gain * rec + inp
            a = torch.tanh(pre)
            h_new = (1.0 - model.alpha) * h + model.alpha * a
            if model.use_slow_memory:
                m_new = (1.0 - model.memory_rate) * m + model.memory_rate * h_new
                y = model.readout(torch.cat([h_new, m_new], dim=-1))
            else:
                m_new = None
                y = model.readout(h_new)

            if which == 0:
                h_ref, m_ref, gain_ref, prev_pred_ref = h_new, m_new, gain, y
            else:
                h_per, m_per, gain_per, prev_pred_per = h_new, m_new, gain, y

        prev_input = x

        if (step + 1) % renorm_every == 0:
            d = (h_per - h_ref).norm().item()
            if d <= 0:
                continue
            log_amplifications.append(float(np.log(d / epsilon)))
            # Renormalisation à ε dans la même direction
            direction = (h_per - h_ref) / d
            h_per = h_ref + epsilon * direction

    if not log_amplifications:
        return float("nan")
    lam_per_step = float(np.mean(log_amplifications)) / renorm_every
    return lam_per_step


@torch.no_grad()
def lyapunov_v2(
    model: AURAv2,
    sequence: torch.Tensor,
    epsilon: float = 1e-6,
    renorm_every: int = 20,
    device: str = "cpu",
) -> float:
    """Benettin pour AURAv2 (alpha=1, tanh direct, gain élargi)."""
    model.eval()
    sequence = sequence.to(device)
    b, T, _ = sequence.shape
    assert b == 1
    hidden = model.hidden_size

    h_ref = torch.zeros(1, hidden, device=device)
    direction = torch.randn(1, hidden, device=device); direction = direction / direction.norm()
    h_per = h_ref + epsilon * direction
    m_ref = torch.zeros_like(h_ref) if model.use_slow_memory else None
    m_per = torch.zeros_like(h_per) if model.use_slow_memory else None
    gain_ref = torch.full((1, 1), float(model.initial_gain), device=device)
    gain_per = gain_ref.clone()
    prev_input = sequence[:, 0, :]
    prev_pred_ref = prev_input.clone()
    prev_pred_per = prev_input.clone()
    prev_prev_ref = prev_input.clone()
    prev_prev_per = prev_input.clone()
    prev_ls_ref = torch.zeros(1, 1, device=device)
    prev_ls_per = torch.zeros(1, 1, device=device)
    logs = []

    def step_one(h, m, gain, pprev, pprevprev, prev_ls, x):
        novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True)
        error = (pprev - x).abs().mean(dim=-1, keepdim=True)
        out_vol = (pprev - pprevprev).abs().mean(dim=-1, keepdim=True)
        gain = model._update_gain(gain, novelty, error, out_vol, prev_ls)
        rec = model.recurrent_projection(h)
        inp = model.input_projection(x)
        if model.use_slow_memory:
            pre = gain * rec + inp + model.memory_projection(m)
        else:
            pre = gain * rec + inp
        a = torch.tanh(pre)
        h_new = a if model.alpha >= 0.999 else (1 - model.alpha) * h + model.alpha * a
        if model.use_slow_memory:
            m_new = (1 - model.memory_rate) * m + model.memory_rate * h_new
            feat = torch.cat([h_new, m_new], dim=-1)
        else:
            m_new = None
            feat = h_new
        y = model.readout(feat)
        ls = model.log_sigma_head(feat).mean(dim=-1, keepdim=True) if model.probabilistic else prev_ls
        return h_new, m_new, gain, y, ls

    for step in range(T):
        x = sequence[:, step, :]
        h_ref, m_ref, gain_ref, y_ref, ls_ref = step_one(h_ref, m_ref, gain_ref, prev_pred_ref, prev_prev_ref, prev_ls_ref, x)
        h_per, m_per, gain_per, y_per, ls_per = step_one(h_per, m_per, gain_per, prev_pred_per, prev_prev_per, prev_ls_per, x)
        prev_prev_ref, prev_pred_ref, prev_ls_ref = prev_pred_ref, y_ref, ls_ref
        prev_prev_per, prev_pred_per, prev_ls_per = prev_pred_per, y_per, ls_per
        prev_input = x
        if (step + 1) % renorm_every == 0:
            d = (h_per - h_ref).norm().item()
            if d <= 0:
                continue
            logs.append(float(np.log(d / epsilon)))
            direction = (h_per - h_ref) / d
            h_per = h_ref + epsilon * direction
    if not logs:
        return float("nan")
    return float(np.mean(logs)) / renorm_every
