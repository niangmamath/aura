# AURA — Adaptive Unstable-Recurrent Architecture

A PyTorch package for recurrent forecasting with a **non-differentiable,
detached gain controller** that keeps the hidden state near the edge of chaos
on non-stationary signals. Source of the article in `docs/AURA_article.docx`.

## Install

```bash
pip install -e .                        # from this repo
# or (planned) pip install aura-rnn
```

Requirements: Python ≥ 3.9, PyTorch ≥ 2.0, numpy.

## Quickstart (Level A — scikit-learn style)

```python
import numpy as np
from aura import AURAv2Forecaster

series = np.sin(np.linspace(0, 20 * np.pi, 2000)).astype(np.float32)
model = AURAv2Forecaster(hidden_size=32, controller="entropy", epochs=5)
model.fit(series[:-200])
forecast = model.predict(series[-264:-200], horizon=100)
```

See `examples/quickstart.py`.

## Drop-in nn.Module (Level B)

```python
from aura import AURAv2
model = AURAv2(input_size=1, hidden_size=64, controller="entropy",
               spectral_scale=1.3, initial_gain=1.2)
y = model(x)   # x: [B, T, D]  ->  y: [B, T, D]
```

Use this to embed AURAv2 in a bigger PyTorch pipeline (`examples/custom_rnn.py`).

## Controller alone (Level C)

```python
from aura.controllers import EntropyController
ctrl = EntropyController(ref=0.05, eta=0.02, g_bounds=(0.5, 4.0))
g_t = ctrl.step(y_t, y_prev)   # scalar, no autograd
```

Plug the AURA control mechanism into your own RNN / Transformer / SSM
(`examples/controller_only.py`).

## When to use AURA (paper-validated scope)

Use AURA when your **training distribution itself contains non-stationarity**
and you want a recurrent model that stays stable at the edge of chaos:

- regime-switching signals (Δ RMSE_100 = +38 %, p = 0.003, d = 0.87, frozen W)
- chaotic parameter drift (Lorenz-63 with drifting ρ)
- continuous frequency drift (chirp)

Do NOT use AURA on quasi-periodic benchmarks (ETT, sunspots) or when training is
stationary and only test time is non-stationary — in those regimes the
controller matches or hurts the fixed baseline (paper Section 4.6, Phase 17).

## Research question

> Under what conditions, and on what tasks, does adaptive regulation of a
> recurrent network's dynamical regime improve forecasting over a fixed regime,
> at matched capacity?

## Résultats principaux (phases 12, 15bis, 16)

- **Phase 12** — regime_switch, W entraînable, n=20 : entropy > fixed,
  Δ=+0.245, Cohen d=0.62, p=0.024.
- **Phase 15bis** — ablation causale (n=20, 3 bras fixed / entropy / random) :
  random ne bat PAS fixed ; entropy écrase random (d=+1.05, p=0.0005). Le
  signal du contrôleur *cause* le bénéfice, pas le mouvement du gain.
- **Phase 16** — généralisation à 4 tâches synthétiques non-stationnaires
  (regime_switch, regime_switch_3, chirp, lorenz_drift) : entropy > fixed en
  direction sur 4/4 tâches, 2/4 significatives à α=0.05.
- **Limite honnête** — aucun bénéfice détecté sur ETTh1/h2, ETTm1, Sunspots
  (données quasi-périodiques) ni avec le `ratio` controller ni après tuning.

## Reproduire en 5 minutes

Vérifier les tests statistiques principaux sans réentraînement, à partir des CSV
versionnés dans `results/` :

```bash
git clone https://github.com/niangmamath/aura && cd aura
pip install -r requirements.txt
python scripts/reproduce_main_result.py
```

Devrait afficher :

```
Phase 12  : Delta=+0.245 | d=+0.62 | p=0.0242
Phase 15b : random - entropy : d=+1.05 | p=0.0005
```

## Reproduire intégralement (~12 h CPU)

```bash
python scripts/download_data.py       # ETTh1/h2, ETTm1, Sunspots, NYC Taxi
python scripts/reproduce_all.py       # enchaîne phases 10a, 11, 12, 15bis, 16
```

Phases individuelles : `python scripts/phase{10a,10b,11,12,13,14,15,15bis,16,17}_*.py`.

## Structure du projet

```
aura/
├── reference/        # AURA v0.1 original figé (ne pas modifier)
├── src/              # Modules de travail
│   ├── config.py           # dataclass sérialisable
│   ├── seeding.py          # reproductibilité (R2)
│   ├── data.py             # Lorenz RK4 (B1), sinusoids, regime_switch, split 70/15/15 (B4)
│   ├── models.py           # Persistence, MLP, RNN, GRU, ESN, AURA (B2 corrigé + variantes)
│   ├── training.py         # loop avec MSE loader entier (B3), early stop, clip
│   ├── evaluation.py       # one-step + autonomous multi-horizon + delayed recall (H3)
│   ├── dynamics.py         # state stats, sensibilité, Lyapunov (Benettin)
│   └── experiments.py      # runner multi-graines, ablations, controller sweep
├── notebooks/
│   └── phase2_pipeline.ipynb   # notebook pilote
├── scripts/
│   └── smoke_test.py       # mini-run bout-en-bout, valide la chaîne
├── experiments/      # configs JSON par expérience (à produire)
├── results/          # checkpoints, figures, tableaux (à produire)
├── docs/             # notes et rapport
└── CHANGELOG.md
```

## Démarrage rapide

```bash
pip install torch numpy matplotlib pandas
python scripts/smoke_test.py     # vérifie que tout passe
jupyter notebook notebooks/phase2_pipeline.ipynb
```

## Hypothèses à falsifier (cahier §6)
- H1 Adaptation — contrôleur adaptatif > gain fixe sous changement de distribution.
- H2 Exploration — régime proche du critique ou chaotique contrôlé aide certaines tâches.
- H3 Mémoire — état rapide + mémoire lente > état rapide seul.
- H4 Robustesse — régulation évite l'instabilité d'un gain fixe trop élevé.
- H5 Généralisation — bénéfices tiennent hors Lorenz.

Un résultat négatif **est** un résultat.

## Règles de travail
1. Toute modification = entrée dans `CHANGELOG.md` + exécution de vérification.
2. `reference/` ne change jamais (point de comparaison).
3. Toute affirmation sur la dynamique interne demande un diagnostic quantitatif
   (`src/dynamics.py`). Pas de « chaotique » sans λ_max > 0 mesuré.
4. Toute comparaison de performance exige : persistence + ≥ 1 baseline récurrente,
   paramètres rapportés, ≥ 3 seeds, test chronologique non vu.
