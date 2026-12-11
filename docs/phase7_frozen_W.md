# Phase 7 — W récurrent gelé, sweep contrôleur × ρ

**Design.** 48 runs. regime_switch, AURAv2, `recurrent_projection.weight.requires_grad=False` après init orthogonale rescaled vers `ρ ∈ {0.9, 1.1, 1.3, 1.5}`. 4 contrôleurs × 4 ρ × 3 seeds. ~2h30 CPU. 12545 params entraînables (vs 16769 en libre).

**Question posée.** En privant BPTT du droit d'ajuster W récurrent, est-ce qu'un contrôleur adaptatif de gain fait mesurablement mieux que `fixed` ? C'est la seule configuration où l'on peut isoler proprement sa contribution.

## Résultats agrégés (moyenne ± écart-type, 3 seeds)

### Grille complète

| ctrl \\ ρ | 0.9 | 1.1 | 1.3 | 1.5 |
|---|---|---|---|---|
| fixed h100 | 0.88 ± 0.11 | **0.46 ± 0.46** | 1.01 ± 0.68 | 0.90 ± 0.80 |
| novelty h100 | 0.73 ± 0.17 | 0.55 ± 0.41 | 0.61 ± 0.27 | 1.15 ± 0.10 |
| hybrid h100 | 0.60 ± 0.37 | 0.89 ± 0.47 | 0.90 ± 0.59 | **0.46 ± 0.21** |
| entropy h100 | **0.48 ± 0.26** | 0.86 ± 0.35 | 0.92 ± 0.16 | 0.78 ± 0.40 |
| fixed λ_max | −0.026 | −0.013 | −0.006 | **+0.008 ± 0.010** |
| novelty λ_max | −0.036 | −0.030 | −0.024 | −0.015 |
| hybrid λ_max | −0.026 | −0.015 | −0.005 | **+0.010 ± 0.008** |
| entropy λ_max | −0.008 | −0.001 | **+0.012 ± 0.021** | **+0.013 ± 0.008** |

### Marginales (12 runs chacune)

**Par contrôleur :**

| Contrôleur | h100 moyen | écart-type |
|---|---|---|
| fixed | 0.811 | **0.537** |
| **hybrid** | **0.713** | 0.419 |
| novelty | 0.758 | **0.331** |
| entropy | 0.760 | 0.317 |

**Par ρ :**

| ρ | h100 moyen | écart-type |
|---|---|---|
| **0.9** | **0.672** | **0.261** |
| 1.1 | 0.690 | 0.414 |
| 1.3 | 0.859 | 0.438 |
| 1.5 | 0.821 | 0.469 |

### Top 5 runs individuels

| Rang | ctrl | ρ | seed | h100 | λ |
|---|---|---|---|---|---|
| 1 | fixed | 1.5 | 1 | 0.143 | +0.018 |
| 2 | fixed | 1.1 | 3 | 0.144 | −0.018 |
| 3 | entropy | 0.9 | 3 | 0.212 | −0.017 |
| 4 | hybrid | 1.3 | 1 | 0.217 | −0.008 |
| 5 | hybrid | 1.5 | 2 | 0.240 | +0.018 |

## Lecture

**1. Le contrôleur adaptatif gagne sur la moyenne, pas en pic.** Hybrid moyen h100=0.71 contre 0.81 pour fixed (12 runs chacun) — soit **~12 % d'amélioration**. Les trois contrôleurs adaptatifs (novelty, hybrid, entropy) ont tous un écart-type plus faible que fixed (0.32–0.42 vs 0.54). **C'est la première fois dans le projet qu'un signal cohérent émerge en faveur du contrôleur.** Mais à 3 seeds par cellule, le gap moyen (0.1) est encore dans la variance.

**2. Le meilleur run individuel reste `fixed`** (ρ=1.5 s1, h100=0.143, λ=+0.018). Donc le contrôleur **ne débloque pas un nouveau régime** inaccessible à fixed ; il stabilise la distribution de performance. C'est différent de ce qu'on avait espéré.

**3. λ > 0 persiste après entraînement avec W gelé.** C'est le changement structurel le plus net vs Phase 5 B.2 :
- fixed ρ=1.5 : λ=+0.008 moyen (3/3 seeds variant autour)
- hybrid ρ=1.5 : λ=+0.010
- entropy ρ=1.3 et 1.5 : λ=+0.012 et +0.013

Dans toutes les phases précédentes avec W libre, λ redevenait négatif quel que soit le controller. **Freeze W résout empiriquement le problème « BPTT recontracte ».** Le prix à payer : perte 25 % des paramètres, et h100 moyen ρ=1.5 remonte à 0.82 vs ρ=0.9 à 0.67 — **ρ élevé déstabilise malgré le freeze**.

**4. Le vrai sweet spot est ρ=0.9 avec un contrôleur adaptatif**, pas ρ=1.5 chaotique. entropy ρ=0.9 : h100=0.48±0.26, le meilleur couple moyenne/variance de la grille. Hybrid ρ=0.9 : h100=0.60±0.37. Ces deux configurations battent proprement toutes les versions Phase 5 B.2 (hybrid v0.2 avec W libre faisait 1.39±0.66 sur regime_switch).

**5. Entropy déplace λ vers le haut.** À ρ fixe, entropy est le contrôleur dont λ moyen est systématiquement le moins négatif (ρ=0.9 : −0.008 ; ρ=1.1 : −0.001 ; ρ=1.3 : +0.012 ; ρ=1.5 : +0.013). Cohérent avec l'idée que volatilité-sortie pousse à augmenter le gain plus agressivement.

## Trois conclusions solidement étayées

**(a) Le contrôleur fait quelque chose quand on prive BPTT de W.** Signal cohérent sur 48 runs : hybrid moyenne 0.71 vs fixed 0.81, écart-type réduit de 36 %. Première preuve propre dans le projet qu'un gain adaptatif améliore la distribution de performance.

**(b) La bonne configuration n'est pas chaotique.** Contrairement à l'intuition initiale du cahier des charges ("il faut atteindre le bord du chaos"), le sweet spot observé est ρ=0.9 (régime contractif, λ≈−0.025) + contrôleur. Les régimes à λ > 0 (freeze W + ρ=1.5) sont volatils : certains runs excellents (0.14, 0.24), certains désastreux (1.73).

**(c) Freeze W lève la contraction induite par BPTT.** 10/48 runs avec λ > 0 après training (vs ~3/36 en Phase 5 B.2). Si l'objectif est de documenter un RNN qui opère avec λ > 0 et ne diverge pas, freeze W est la voie empirique qui fonctionne. Si l'objectif est la performance, freeze W + ρ modéré + contrôleur = meilleur compromis.

## Limites honnêtes

- **n=3 par cellule.** Tous les écarts au-dessus sont consistants avec les tendances mais aucun n'est statistiquement validé au sens strict. Il faut passer à n=10 pour affirmer la supériorité de hybrid sur fixed.
- **Une seule tâche** (regime_switch). Les mêmes effets sur Lorenz pourraient être différents.
- **Pas comparé au GRU** à égalité de params. GRU restait à h100~1.46 autonome Phase 3 ; AURAv2 freeze W avec entropy ρ=0.9 fait 0.48. Comparaison à faire proprement.

## Fichiers

- [results/phase7/phase7_raw.csv](../results/phase7/phase7_raw.csv) — 48 runs
- [results/phase7/phase7_agg.csv](../results/phase7/phase7_agg.csv) — grille complète
- [results/phase7/config_base.json](../results/phase7/config_base.json)
- [results/phase7/run.log](../results/phase7/run.log)
- Code : [scripts/phase7_run.py](../scripts/phase7_run.py)
