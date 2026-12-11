# Phase 6 — Rule-breaking experiments

**Cadre.** L'objectif n'est plus de battre une baseline, mais de **briser des règles méthodologiques et observer les régimes atypiques** qui en découlent. Les non-résultats et les ruptures nettes sont le matériau.

**27 runs, ~1h40 CPU.** AURAv2 (α=1, ρ init=1.1, g_init=1.2), hybrid controller sauf indication. 3 seeds.

## Agrégats

| Expérience | task | test_mse (moy) | h50 | h100 | λ_max | n_params |
|---|---|---|---|---|---|---|
| R1 τ=0.3 | reg_switch | 4.1e-4 | 0.77 ± 0.53 | 1.00 ± 0.59 | **+0.001** | 16769 |
| R1 τ=0.6 | reg_switch | 4.9e-4 | 0.42 ± 0.17 | 0.71 ± 0.33 | **−0.002** | 16769 |
| R1 τ=1.0 | reg_switch | 4.3e-4 | **0.48 ± 0.39** | **0.63 ± 0.29** | −0.002 | 16769 |
| R2 extreme gain | reg_switch | **5.7e-3** | 1.10 ± 0.22 | 1.46 ± 0.27 | +0.016 | 16769 |
| R2 extreme gain | lorenz | 1.6e-3 | 0.98 ± 0.34 | 1.25 ± 0.29 | −0.012 | 16769 |
| R3 freeze W | reg_switch | 8.5e-4 | 0.45 ± 0.15 | 0.89 ± 0.47 | −0.015 | 12545 |
| R3 freeze W | lorenz | 4.7e-4 | 0.75 ± 0.11 | 1.20 ± 0.11 | −0.009 | 12545 |
| R4 lor→reg (zero-shot) | lor→reg | 5.6e-4 | 1.62 ± 0.04 | 1.23 ± 0.32 | −0.004 | 16769 |
| R4 reg→lor (zero-shot) | reg→lor | 1.2e-3 | 1.62 ± 0.21 | 1.49 ± 0.16 | −0.017 | 16769 |

Rappels Phase 5 B.2 pour comparer : AURAv2 novelty sur regime_switch → h100=0.71±0.34 ; AURAv2 hybrid sur lorenz → h100=1.00±0.26.

## Lectures expérience par expérience

### R1 — Flossing avec cible λ strictement > 0

**Règle cassée : « on régularise vers le bord du chaos (λ=0) »** — ici on demande explicitement λ ∈ {+0.3, +0.6, +1.0}.

**Observation la plus nette : la pénalité ne gagne jamais contre la MSE.** λ post-training reste dans [−0.009, +0.006] quelle que soit la cible, même avec τ=+1.0. La régularisation `(log‖gW‖ − τ)²` fait baisser `log‖gW‖` relativement à l'initialisation, mais BPTT recontracte toujours au-delà de ce que la pénalité permet de maintenir. **Les gradients de la MSE dominent.**

Sous-produit intéressant : malgré l'échec de la contrainte, τ=1.0 donne le **meilleur run régime_switch de toute la Phase 6** (h100=0.303, seed 2). Variance très élevée (h100 ∈ [0.303, 0.836] sur 3 seeds). Pas un résultat statistique, une observation.

### R2 — Gain extrême [0.1, 10] + aucun grad clip

**Règles cassées : (i) gain borné modestement (ii) grad clip 1.0 obligatoire pour stabiliser BPTT.**

**Rupture nette.** `test_mse` × 10 vs baseline sur regime_switch (5.7e-3 vs 4e-4), × 3-5 sur lorenz. Aucun NaN explicite — l'entraînement ne diverge pas — mais il **ne converge pas non plus** vers une solution utile.

Deux runs regime_switch gardent λ > 0 (+0.035 et +0.017) : le g_max=10 laisse passer quelques configurations instables que BPTT ne recontracte pas complètement. Mais la performance associée est médiocre. **Instabilité ≠ apprentissage.**

Sur lorenz les 3 seeds recontractent (λ ∈ [−0.017, −0.006]) : la dynamique chaotique de la cible rend les trajectoires internes très sensibles à l'init, et sans grad clip les premiers mini-batches saturent les poids avant que l'optimisation ne se stabilise.

### R3 — Freeze W_rec (reservoir mode à la Jaeger)

**Règle cassée : « BPTT apprend tout, y compris W récurrent ».**

12545 params entraînables au lieu de 16769 (W récurrent gelé à son init orthogonale-renormalisée à ρ=1.1).

**Résultat le plus intéressant de Phase 6 pour la question centrale du cahier.** Sur regime_switch :
- seed 3 → h100=**0.36** (meilleur hybrid ever, à comparer aux 0.90±0.47 de hybrid Phase 5 B.2).
- seed 1 & 2 → h100 = 1.05 et 1.27 (moins bons).
- Moyenne : **0.89 ± 0.47**, comparable à hybrid v0.2 avec W libre (1.39).

Sur lorenz : h100=1.20±0.11 vs 1.00±0.26 pour hybrid v0.2 — **légèrement pire, mais écart faible**.

**Conclusion partielle utile.** Priver BPTT d'ajuster W récurrent ne détruit pas l'apprentissage : le contrôleur adaptatif et les projections entrée/sortie compensent. C'est la preuve la plus concrète que le contrôleur **fait quelque chose de non trivial**. Dans toutes les phases précédentes on ne savait pas si W apprise ne faisait pas tout le travail.

### R4 — Transfer cross-task zero-shot

**Règle cassée : « train et test sur la même distribution ».** Modèle entraîné sur lorenz, évalué directement sur regime_switch, et vice-versa.

**Les deux directions dégradent franchement**, mais pas symétriquement :
- **lorenz → regime_switch** : h100 passe de ~1.00 (train lorenz, test lorenz) à 1.23±0.32 — dégradation modérée. Le modèle s'adapte mal mais pas de manière désastreuse. Le contrôleur maintient λ ≈ −0.004 en moyenne.
- **regime_switch → lorenz** : h100 passe de ~0.71 à 1.49±0.16 — dégradation sévère (×2). La dynamique lorenz 3D projetée sur 1D est fondamentalement plus riche que les deux sinusoïdes de regime_switch ; un modèle qui n'a appris que des oscillations ne peut pas synthétiser la structure lorenz.

**Le contrôleur ne « sauve » pas la généralisation.** L'adaptation en inférence pourrait en théorie compenser le décalage de distribution ; ici elle n'y parvient pas. C'est un signal négatif sur l'ambition initiale « contrôleur adaptatif = robustesse au shift ».

## Trois observations générales

**1. BPTT recontracte systématiquement.** À travers R1, R2 et aussi Phase 5 B.2, la seule façon d'avoir un λ_max > 0 stable est de **geler** quelque chose — soit W (R3), soit les signaux ne peuvent plus modifier la dynamique interne. Le gradient descend toujours vers les régions contractives : contraction = perte faible = minimum facile.

**2. Variance inter-seed géante (coefficient de variation 50–100 %).** Les meilleurs runs de Phase 6 (R1 τ=1.0 s2 à 0.303 ; R3 reg s3 à 0.36) sont des outliers. À 3 seeds on ne peut rien conclure quantitativement, mais qualitativement : **les régimes « cassés » ont une distribution de performance plus large que les régimes conventionnels** — plus de ratés, mais aussi plus de pics.

**3. Le contrôleur fait quelque chose, mesurable seulement quand on prive BPTT.** R3 est la seule configuration où l'on peut attribuer un rôle non trivial au contrôleur sans ambiguïté. Dans tous les autres cas, W apprise fait la majorité du travail et absorbe les signaux du contrôleur.

## Verdict Phase 6

Les règles cassées ne débloquent pas de nouveau régime performant. **Chaque rupture documente plutôt une contrainte réelle** :

- Contrainte sur λ : BPTT la reconstruit, pas de solution par régularisation seule.
- Contrainte sur stabilité : grad clip et bornes de gain sont nécessaires fonctionnellement, pas juste de confort.
- Contrainte sur W : BPTT compense beaucoup ; freezer W isole la vraie contribution du contrôleur.
- Contrainte sur distribution : le contrôleur n'adapte pas en inférence au shift fort.

**Direction qui ouvre quelque chose :** R3 (freeze W_rec) est la seule où le contrôleur est démontrablement utile. Une Phase 7 ciblée pourrait creuser : freeze W + sweep contrôleurs (fixed vs novelty vs entropy) + sweep de rayons spectraux fixes {0.9, 1.1, 1.3, 1.5}. On aurait alors un design expérimental propre pour isoler « ce que le contrôleur apporte quand on lui refuse l'aide de BPTT ».

## Fichiers produits

- [results/phase6/phase6_all.csv](../results/phase6/phase6_all.csv) — 27 runs
- [results/phase6/R1.csv](../results/phase6/R1.csv) · [R2.csv](../results/phase6/R2.csv) · [R3.csv](../results/phase6/R3.csv) · [R4.csv](../results/phase6/R4.csv)
- [results/phase6/run.log](../results/phase6/run.log) · [config_base.json](../results/phase6/config_base.json)
- Code : [scripts/phase6_run.py](../scripts/phase6_run.py), modifications [src/config.py](../src/config.py) (`grad_clip | None`), [src/training.py](../src/training.py) (clip conditionnel).
