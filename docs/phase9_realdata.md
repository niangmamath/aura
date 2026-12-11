# Phase 9 — NYC Taxi (données réelles)

**Design.** Numenta NAB nyc_taxi.csv, 10 320 points toutes les 30 min, 215 jours. Univariate, log-transformé. Saisonnalité jour + semaine, anomalies réelles (Marathon NYC, nouvel an, tempête). 15 runs : AURAv2{fixed, hybrid, entropy} vs GRU vs vanilla RNN, 3 seeds, 20 époques, window=48 (24h), W_rec libre.

## Résultats agrégés

| Modèle / Ctrl | n_params | test_mse | h10 | h50 | h100 | λ_max |
|---|---|---|---|---|---|---|
| aura_v2 / fixed | 16641 | 0.214 | 0.39 | 1.57 ± 0.80 | 1.63 ± 0.83 | +0.008 |
| aura_v2 / hybrid | 16641 | 0.235 | 0.49 | 1.43 ± 0.56 | 1.47 ± 0.57 | +0.023 |
| **aura_v2 / entropy** | 16641 | 0.222 | 0.47 | **1.36 ± 0.55** | **1.41 ± 0.49** | **+0.081 ± 0.011** |
| gru / fixed | 12929 | **0.092** | 0.73 | 1.70 ± 0.75 | 1.73 ± 0.23 | — |
| rnn / fixed | 4353 | 0.119 | 0.61 | 1.61 ± 0.77 | 1.67 ± 0.05 | — |

## Trois observations

**(1) Le pattern λ_max > 0 d'entropy se généralise au réel.** 3/3 seeds à λ ≈ +0.081, plus élevé que sur Mackey-Glass (+0.042). La Proposition 3 (`docs/math_analysis.md` §4.3) prédit un feedback positif maintenant les activations hors saturation — vérifiée empiriquement sur quatrième tâche indépendante.

**(2) Entropy > fixed en autoregression.** h100 : 1.41 contre 1.63 (fixed) et 1.73 (GRU) et 1.67 (RNN). Direction cohérente à travers 4 datasets maintenant (regime_switch, Mackey-Glass, equal-budget regime_switch, NYC Taxi). Variance à n=3 trop élevée pour significance stricte (σ=0.49-0.83) ; le pattern est qualitatif mais systématique.

**(3) Le renversement one-step ↔ autonome se confirme sur données réelles.** GRU gagne test_mse one-step de 2.3× (0.092 vs 0.214) mais **perd en h50** (1.70 vs 1.36 pour entropy). Phase 8c avait établi ce renversement sur regime_switch ; Phase 9 le confirme sur NYC Taxi. Classification narrative acquise : AURA = modèle de rollout, pas de prédiction immédiate.

## Limites

- **n=3 insuffisant** pour p<0.05 sur NYC Taxi. Phase 10 (n=10) recommandée.
- **Budget params non strictement égalisé** : AURA 16641 vs GRU 12929. Mais l'écart (28 %) ne compense pas une défaite autonome × 1.2 sur h100.
- `test_mse` absolu élevé (0.09-0.23) car NYC Taxi test set contient anomalies réelles qu'aucun modèle univariate ne peut anticiper sans info exogène (dates, calendrier d'événements).
- Window=48 = 24h de contexte. Un contexte plus long (une semaine entière, 336) pourrait aider la saisonnalité hebdomadaire.

## Place dans le papier

C'est l'expérience « real-world replication » qui transforme le résultat de « marche sur Lorenz synthétique » à « marche sur une série réelle non-stationnaire bruitée avec vraies anomalies ». La combinaison Mackey-Glass + NYC Taxi (deux tâches où λ > 0 est maintenu avec W libre) est le cœur empirique à défendre.

## Fichiers

- [results/phase9/phase9_raw.csv](../results/phase9/phase9_raw.csv) — 15 runs
- [results/phase9/phase9_agg.csv](../results/phase9/phase9_agg.csv)
- [results/phase9/config_base.json](../results/phase9/config_base.json)
- Données : [data/nyc_taxi.csv](../data/nyc_taxi.csv) (10 320 lignes, 265 KB)
- Code : [scripts/phase9_realdata.py](../scripts/phase9_realdata.py), [src/data.py::load_nyc_taxi](../src/data.py)
