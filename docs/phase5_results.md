# Phase 5 B.2 — AURA v0.2 vs 3 baselines

**Objectif.** Tester si (a) l'architecture AURA peut *vraiment* atteindre λ_max > 0 après rebuild et (b) si une régulation adaptative du gain apporte un avantage mesurable face à des baselines modernes à architecture identique.

## Modifications AURA v0.2

| Aspect | v0.1 | v0.2 |
|---|---|---|
| Mélange convexe | `h = (1−α)h + α·tanh(…)`, α=0.35 | `h = tanh(…)` (α=1) |
| g_max | 2.5 | 4.0 |
| ρ init | 0.95 | 1.1 |
| g_init | 1.0 | 1.2 |

**λ_max atteignable sans entraînement** (vérifié `rho=1.1, g=1.5 → λ=+0.04` ; `rho=1.5, g=1.0 → λ=+0.02`). L'« Unstable » d'AURA n'est plus structurellement nié.

## Variantes comparées (6 × 3 seeds × 2 tâches = 36 runs, ≈ 1h55 CPU)

Toutes construites sur AURAv2 pour comparer à architecture égale ; seule diffère la source du signal de contrôle du gain.

- `aura_v2_novelty` : `|x_t − x_{t−1}|` (signal historique)
- `aura_v2_error` : `|ŷ_{t−1} − x_{t−1}|`
- `aura_v2_hybrid` : moyenne des deux (cœur AURA)
- `floss` : gain fixe, pénalité Jacobienne `(log‖gW‖_2 − 0)²` pendant l'entraînement (Gradient Flossing simplifié)
- `entropy_gain` : signal = volatilité sortie `|ŷ_{t−1} − ŷ_{t−2}|` (proxy entropie en régression, Noradrenergic-style)
- `uncertainty_gain` : tête log-σ apprise (NLL gaussienne), signal = log-σ (eLife-style)

## Résultats agrégés (moyenne ± écart-type, 3 seeds)

### regime_switch

| Variante | test_mse | auto_rmse h50 | auto_rmse h100 | λ_max |
|---|---|---|---|---|
| aura_v2_novelty | 3.70e-4 ± 5e-5 | 0.43 ± 0.16 | **0.71 ± 0.34** | −0.025 ± 0.005 |
| aura_v2_error | 3.77e-4 ± 2e-5 | 0.46 ± 0.24 | 0.79 ± 0.59 | +0.014 ± 0.024 |
| aura_v2_hybrid | 4.22e-4 ± 8e-5 | 0.90 ± 0.47 | 1.39 ± 0.66 | −0.019 ± 0.004 |
| floss | 4.17e-4 ± 3e-5 | 0.83 ± 0.78 | 0.93 ± 0.62 | **−0.002 ± 0.007** |
| entropy_gain | 4.22e-4 ± 1e-5 | **0.58 ± 0.75** | **0.61 ± 0.68** | **+0.021 ± 0.027** |
| uncertainty_gain | 3.71e-4 ± 8e-5 | 1.08 ± 0.56 | 1.14 ± 0.51 | −0.060 ± 0.002 |

### lorenz

| Variante | test_mse | auto_rmse h50 | auto_rmse h100 | λ_max |
|---|---|---|---|---|
| aura_v2_novelty | 2.53e-4 ± 3e-5 | 0.88 ± 0.19 | 1.36 ± 0.04 | −0.028 ± 0.003 |
| aura_v2_error | 2.58e-4 ± 4e-5 | 1.27 ± 0.49 | 1.26 ± 0.33 | +0.001 ± 0.010 |
| aura_v2_hybrid | **2.41e-4 ± 2e-5** | **0.75 ± 0.30** | **1.00 ± 0.26** | −0.017 ± 0.004 |
| floss | 3.22e-4 ± 1e-4 | 1.03 ± 0.51 | 0.94 ± 0.30 | −0.000 ± 0.007 |
| entropy_gain | 2.80e-4 ± 7e-5 | 0.96 ± 0.64 | 1.15 ± 0.71 | +0.006 ± 0.008 |
| uncertainty_gain | 4.58e-4 ± 1e-4 | 1.46 ± 0.12 | 1.32 ± 0.12 | −0.060 ± 0.004 |

## Lecture

**1. Rebuild réussi au niveau structurel, pas au niveau dynamique post-entraînement.**
Trois variantes maintiennent λ_max ≈ 0 ou légèrement positif après BPTT : `aura_v2_error` (+0.014), `floss` (≈ 0), `entropy_gain` (+0.021). Les autres recontractent (λ ≈ −0.02 à −0.06). Le gain conçu pour autoriser l'instabilité ne suffit donc pas si le contrôleur tire systématiquement le gain vers le bas (cas `uncertainty_gain` : la loss NLL incite à accroître log-σ, ce qui — paradoxalement — fait descendre le signal de contrôle sous sa référence).

**2. Pas de gagnant franc.** Sur regime_switch, `entropy_gain` a le meilleur h100 moyen (0.61) mais un écart-type de 0.68 — un run excellent (0.10), un désastreux (1.38), un moyen (0.35). Sur lorenz, `aura_v2_hybrid` reprend la tête (h100=1.00±0.26) mais reste λ-contractif. **Aucune variante ne bat l'autre de manière significative** à 3 seeds.

**3. Comparaison à Phase 3.**
Rappel : GRU donnait h50=1.46 sur regime_switch autonome (vs AURA v0.1 à 0.66). Ici AURA v0.2 novelty/hybrid tient h50 ≈ 0.43–0.90 — même ordre que v0.1, **pas d'amélioration nette** malgré l'architecture refaite.

**4. Gradient Flossing fonctionne comme annoncé** : c'est la seule variante dont λ_max moyen converge vers 0 avec faible variance sur les deux tâches (±0.007). Mais performance comparable à AURA sur regime_switch, et moins bonne sur lorenz (test_mse 3.22e-4 vs 2.41e-4 pour hybrid). **La régularisation λ→0 à elle seule n'apporte rien sur ces tâches.**

**5. `uncertainty_gain` est clairement dominé.** NLL gaussienne pousse log-σ vers des valeurs qui destabilisent le contrôleur dans un sens unique. Pas viable tel quel.

**6. Variance inter-seed très élevée partout.** Sur regime_switch, `entropy_gain` a σ(h100)=0.68 pour une moyenne de 0.61 — coefficient de variation > 100 %. Les conclusions à 3 seeds sont fragiles ; il faudrait 10+ seeds pour départager.

## Verdict B.2

**Résultat scientifique honnête.**

- L'affirmation « AURA est une nouvelle architecture IA basée sur la théorie du chaos » reste **non démontrée**. Malgré l'autorisation structurelle (ρ>1, g_max=4, mix convexe retiré), BPTT recontracte la plupart des configurations. Seules `floss`, `error` et `entropy_gain` conservent λ ≈ 0 en moyenne — mais sans gagner en performance pour autant.
- L'intersection non couverte identifiée en Phase 5a (RNN BPTT + λ online + signal combiné + λ cible mobile + mémoire lente + forecasting sous shift) **n'est pas défendable comme contribution** : ni les signaux de contrôle originaux d'AURA (novelty/error/hybrid) ni les variantes modernes (entropy/uncertainty) ne dominent clairement une baseline.
- **Le seul résultat solide** : Gradient Flossing simplifié atteint sa cible λ_max→0 avec faible variance sur les deux tâches, confirmant l'approche d'Engelken 2023. Mais sans supériorité performative ici.

**Direction possible après B.2** (non lancée dans cette phase) :
- Augmenter n_seeds à 10+ pour regime_switch autonome h100 et re-tester si l'une des variantes bat significativement AURA v0.1 / GRU.
- Tester un *scheduling* de la régularisation Flossing qui cible λ>0 (pas 0), pour vérifier si un régime strictement instable + mémoire lente améliore la prévision sous shift.
- B.3 (changer d'architecture) devient plus défendable : si un RNN BPTT ne tire pas parti d'un contrôleur adaptatif, state-space ou Transformer+gain modulé méritent d'être testés.

## Fichiers produits

- [results/phase5/phase5_raw.csv](../results/phase5/phase5_raw.csv) — 36 runs
- [results/phase5/phase5_agg.csv](../results/phase5/phase5_agg.csv) — moyennes ± σ
- [results/phase5/config_base.json](../results/phase5/config_base.json)
- [results/phase5/run.log](../results/phase5/run.log)

Code :
- [src/models.py](../src/models.py) : `AURAv2` + fabrique `build_model("aura_v2", cfg)`
- [src/training.py](../src/training.py) : `floss_weight`, NLL probabiliste, `_jacobian_log_norm`
- [src/dynamics.py](../src/dynamics.py) : `lyapunov_v2` adapté au nouveau forward
- [scripts/phase5_run.py](../scripts/phase5_run.py) : runner Phase 5
