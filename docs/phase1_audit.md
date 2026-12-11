# Phase 1 — Audit technique et scientifique de AURA v0.1

Date : 2026-12-07
Source : `reference/aura_v01_original.py` et `reference/AURA_v0_1_original.ipynb`
Environnement : Python 3.14, torch 2.13 CPU, numpy 2.5, Windows 10.

Phase 1 = *lire, exécuter, identifier bugs et hypothèses implicites*. Elle précède
tout développement nouveau. Aucune modification du code original n'a été faite ici ;
les corrections sont implémentées en Phase 2 dans `src/` (voir CHANGELOG.md).

---

## 1. Diagnostic priorisé

### Bugs certains

**B1 — `generate_lorenz` intègre deux fois.** La première boucle (lignes 105–122)
est morte : la condition `len(values) >= cfg.burn_in` ne peut jamais être vraie
puisque rien n'est jamais `append` avant, et `elif len(values) == 0: pass` est un
no-op. Toute la première boucle est inutile mais coûte N RK4 iterations.
**Chiffré** : 0.84 s pour la fonction entière à n_points=14000 ; ~50 % perdus
dans la boucle morte. Pas critique, mais trompeur et à retirer.

**B2 — Fuite autograd dans le contrôleur.** `gain = gain + controller_rate * (novelty - ref)`
est appliqué à chaque pas (ligne 235) sans `.detach()`. Le commentaire affirme
« le contrôleur n'est pas entraîné par gradient », mais `gain` reste dans le
graphe autograd et BPTT traverse la boucle de contrôle. Sémantique annoncée fausse.

**B3 — MSE de « validation » calculée sur 8 fenêtres seulement.** Lignes 408–418 :
`sample_x = x_val[:8]`. Les chiffres rapportés (`AURA : 0.000274`, `GRU : 0.000038`
dans le run du 2026-12-07) ne portent QUE sur 8 fenêtres contiguës du val set,
pas sur l'ensemble validation entier. Aucune valeur statistique.

**B4 — Pas de split test.** Il n'y a que train/val (75/25). Toute la sélection
de modèle et le rapport final se font sur le même ensemble. Impossible d'estimer
la généralisation réelle.

### Risques méthodologiques

**R1 — Fenêtres indépendantes sur la même trajectoire.** `make_windows` est bien
appliqué séparément à chaque segment (pas de fuite au niveau fenêtre), MAIS le
split 75/25 point-à-point sur une unique trajectoire de Lorenz signifie que train
et val viennent du même attracteur. Évaluation sous-estime la difficulté réelle.

**R2 — Seed non remis avant chaque modèle.** `set_seed` est appelé une seule fois
au début de `main`. AURA est instancié avant GRU → initialisations différentes.
Comparaison inéquitable à l'initialisation.

**R3 — Baselines manquantes.** Seul GRU est comparé. Aucune persistance, MLP, RNN
vanilla ni ESN. Impossible de dire si AURA bat quoi que ce soit de non-trivial.

**R4 — Budget paramètres non reporté.** AURA a `input_projection + recurrent +
memory + readout(2h→h→1)` ; GRU a 3 portes. À hidden_size=64 égal, AURA ≈ 16 641
paramètres (comptés en Phase 2), GRU ≈ 12 929. Comparaison déséquilibrée.

**R5 — Évaluation = teacher forcing à un pas.** Le modèle voit la vraie valeur
`x(t)` à chaque pas et prédit `x(t+1)`. Sur Lorenz à dt=0.01, la persistance
(`ŷ=x`) fait déjà très bien parce que la trajectoire est continue. Aucune
évaluation multi-horizon autonome.

**R6 — Un seul seed.** Les écarts AURA vs GRU ne sont pas interprétables sans
multi-graines.

### Limites scientifiques

**L1 — Signal de contrôle non justifié.** Gain piloté par `|x(t) − x(t−1)|`
comparé à une référence fixe `0.15`. Rien ne lie ce signal à la performance ou
à la stabilité dynamique. Hypothèse explicite du cahier, à tester, pas à défendre.

**L2 — Pas de diagnostic dynamique.** Aucune mesure de norme d'état, saturation
tanh, sensibilité aux conditions initiales, Lyapunov. **Impossible d'affirmer un
régime « critique » ou « chaotique ».** Chiffré en Phase 2 : λ_max_interne ≈ −0.12/pas
sur un micro-run → AURA tel qu'initialisé est **contractif**. Le "U" (Unstable)
d'AURA n'est pas justifié par les faits.

**L3 — Mémoire lente non évaluée.** Pas d'ablation.

**L4 — Lorenz seul.** Pas de tâche non chaotique ni de changement de distribution.

**L5 — Contrôleur délibérément non différentiable mais raison non documentée.**

---

## 2. Exécution de la v0.1 originale (30 époques, 1 seed=42, CPU)

Log complet : `results/v0_1_original_run.log`.
Artefacts : `results/v0_1_original/aura_results.png`, `aura_v01_checkpoint.pt`.

### Convergence

| Modèle | Train MSE époque 30 | Val MSE époque 30 (loader entier) | MSE rapportée (8 fen., B3) |
|---|---|---|---|
| AURA | 0.000344 | 0.000308 | 0.000274 |
| GRU  | 0.000124 | 0.000118 | 0.000038 |

Observations :
- **Les deux modèles convergent.** AURA démarre très vite (val ~ 7e-3 dès l'ép. 2)
  puis stagne autour de 3e-4. GRU descend plus lentement mais plus bas (~ 1.2e-4).
- **GRU bat AURA d'un facteur ≈ 2.6× sur la val loader entière, ≈ 7× sur les
  8 fenêtres rapportées.** Sur un seul seed, sans budget paramètres égalisé,
  sans test tenu à l'écart, sans persistance en face.
- L'instabilité de la val d'AURA à l'ép. 23 (0.000347 → 0.001231 puis retour)
  suggère une sensibilité d'optimisation que l'early stopping (absent) aurait
  dû couvrir.

### Contrôleur de gain (sur 8 fenêtres de val)

- Gain moyen : **0.9444**
- Gain min : 0.8887
- Gain max : 0.9977

Le contrôleur reste donc dans une bande étroite autour de 0.95, loin des bornes
`[0.5, 2.5]` affichées. **Le mécanisme adaptatif annoncé est, en pratique,
quasi-inactif sur cette tâche.** L'effet « adaptation » ne peut pas être
observé puisque le gain ne varie presque pas.

---

## 3. Conclusions de Phase 1

1. Le pipeline original fonctionne et converge, mais les métriques affichées sont
   trompeuses (B3, B4, R6).
2. **Sur une comparaison même imparfaite (1 seed, pas de persistance, budget
   paramètres inégal), GRU bat AURA sur la tâche de référence.** C'est le fait
   le plus important à retenir avant toute Phase 3.
3. **Le contrôleur adaptatif reste quasi-constant** → la variable indépendante
   centrale du projet (régulation du régime) n'exerce presque aucune influence
   observable dans la v0.1 telle quelle.
4. Aucun diagnostic dynamique → impossible de justifier la dénomination
   « Unstable-Recurrent ».

Ces constats définissent le programme de Phase 2 : fiabiliser le pipeline, ajouter
les baselines manquantes, le multi-graines, les diagnostics dynamiques et la
prévision autonome avant toute comparaison sérieuse.

---

## 4. Plan de correction minimal (Phase 2)

1. B1 — supprimer la boucle morte.
2. B2 — `.detach()` sur le gain ; mesures de contrôle sous `torch.no_grad()`.
3. B3 — MSE agrégée sur le DataLoader entier.
4. B4 — split chronologique 70/15/15, normalisation train-only.
5. R2 — `set_seed` immédiatement avant chaque instanciation de modèle.
6. R3 — baselines : persistance, MLP, RNN, GRU, ESN.
7. R4 — compteur de paramètres rapporté systématiquement.
8. R5 — évaluation autonome multi-horizon par ré-injection.
9. R6 — runner multi-graines avec moyenne ± écart-type.
10. L2 — diagnostics dynamiques : norme d'état, saturation tanh, sensibilité,
    exposant de Lyapunov (Benettin à deux trajectoires).

Toutes ces corrections sont implémentées dans `src/` (voir Phase 2 du CHANGELOG).
