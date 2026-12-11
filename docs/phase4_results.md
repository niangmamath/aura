# Phase 4 — Ablations, sweep contrôleur, sweep rayon spectral + λ_max

Date : 2026-12-07
Durée : ≈ 95 min CPU
Script : `scripts/phase4_run.py` · Log : `results/phase4_run.log` · Données : `results/phase4/*.csv`

Trois expériences menées sur 3 seeds chacune :
A) ablations AURA sur `regime_switch` ;
B) sweep du contrôleur sur `regime_switch` ;
C) sweep du rayon spectral de W sur `lorenz`, avec estimation λ_max après entraînement.

---

## A) Ablations — le contrôleur et la mémoire lente contribuent, inégalement

Tâche : `regime_switch`. Métrique discriminante : auto RMSE à h=50 (h=100 non fiable).

| Variante | Contrôleur | Mémoire lente | auto RMSE h=10 | **auto RMSE h=50** | diag_gain_mean |
|---|---|---|---|---|---|
| aura_novelty_mem (complet) | novelty | ON | 0.124 ± 0.050 | **0.662 ± 0.376** | 0.809 |
| aura_fixed_mem             | fixed   | ON | 0.153 ± 0.061 | 1.146 ± 0.761 | 1.000 |
| aura_novelty_nomem         | novelty | OFF | 0.230 ± 0.025 | **1.644 ± 0.139** | 0.809 |

Lecture :
- **Retirer la mémoire lente dégrade h=50 de ×2.5** (0.66 → 1.64). H3 soutenue : la trace
  lente améliore nettement la prévision autonome à moyen horizon.
- **Retirer le contrôleur dégrade h=50 de ×1.7** (0.66 → 1.15). Soutien partiel à H1.
- Les deux composants comptent, mais la mémoire lente est le facteur dominant.
- Le one-step est insensible aux ablations (3 variantes ≈ 7e-4). Confirme que **la MSE
  one-step ne distingue pas ces modèles** — il faut l'évaluation autonome.

---

## B) Sweep du contrôleur — `novelty` gagne, `error` compétitif à h=10

Tâche : `regime_switch`, 3 seeds par variante.

| Contrôleur | auto RMSE h=10 | **auto RMSE h=50** | gain_mean (moyenné sur la fenêtre) |
|---|---|---|---|
| fixed   | 0.153 ± 0.061 | 1.146 ± 0.761 | 1.000 |
| novelty | 0.124 ± 0.050 | **0.662 ± 0.376** | 0.809 |
| error   | **0.115 ± 0.011** | 0.936 ± 0.423 | 0.940 |
| hybrid  | 0.126 ± 0.051 | 0.804 ± 0.445 | 0.884 |

Lecture :
- `novelty` meilleur à h=50 ; `error` meilleur et plus stable (σ = 0.011) à h=10.
- `hybrid` entre les deux, pas gagnant.
- Les quatre variantes convergent avec gain_mean ∈ [0.81, 1.00] — bande très étroite.
  **Le contrôleur fait bouger le gain de ≤ 20 % autour de 1.0 ; il n'explore JAMAIS
  ses bornes [0.5, 2.5].** La plage utilisée reste < 10 % de la plage nominale.
- → Hypothèse de travail pour Phase 5 : accélérer `controller_rate` (×10) et/ou resserrer
  les bornes à [0.6, 1.4] pour que le contrôleur bouge de façon mesurable.

---

## C) Sweep rayon spectral + λ_max — AURA reste contractive partout

Tâche : `lorenz`, contrôleur `fixed` (pour isoler l'effet de ρ), 3 seeds.

| spectral_scale ρ | test MSE | auto h=10 | **λ_max / pas** (mesuré) | régime |
|---|---|---|---|---|
| 0.80 | 3.3e-4 | 0.148 | **−0.062 ± 0.004** | contractif |
| 0.95 | 3.5e-4 | 0.112 | **−0.053 ± 0.006** | contractif |
| 1.00 | 3.4e-4 | **0.105** | **−0.047 ± 0.005** | contractif |
| 1.05 | 3.5e-4 | 0.135 | **−0.051 ± 0.004** | contractif |
| 1.20 | 3.6e-4 | 0.151 | **−0.042 ± 0.011** | contractif |

### Résultat fondamental
> **λ_max reste strictement négatif sur toute la plage testée, y compris ρ=1.20.**
> La dynamique interne d'AURA v0.1 est contractive. Le « U » (Unstable) de l'acronyme
> n'est pas atteignable avec l'équation actuelle, quel que soit le rayon spectral.

### Pourquoi
L'équation `h_{t+1} = (1-α) h_t + α tanh(g W h_t + U x_t + V m_t)` a pour Jacobien linéaire
en h : `(1-α) I + α g · diag(1 - a²) · W`. Pour `α=0.35` et `|1 - a²| ≤ 1`, la borne
opérateur est au mieux `(1-α) + α g ρ = 0.65 + 0.35 g ρ`. À g=1, ρ=1.0, c'est
exactement 1 — bord de stabilité linéaire ; à g=1, ρ=1.2 → 1.07. Mais la **saturation
non linéaire de `tanh`** réduit `|1 - a²|` dès que la pré-activation sort de [-1, 1],
et le terme (1-α)I est un amortisseur fixe. **Résultat empirique** : même avec ρ=1.20,
λ_max reste ≈ −0.04/pas.

### Conséquence scientifique
**H2 (bénéfice d'un régime proche du critique ou chaotique) ne peut pas être testée
avec l'architecture AURA v0.1.** Pour accéder à λ_max > 0, il faudrait :
1. Supprimer le mix convexe `(1-α)h + αa` (passer à `h_{t+1} = tanh(g W h_t + U x_t)`).
2. Ou remonter g_max ≥ 3–5 et laisser le contrôleur l'explorer.
3. Ou autoriser la lecture non bornée (retirer tanh dans la boucle et ne tanh-er qu'en sortie).

### Trade-off observé
- Perf one-step quasi identique sur toute la plage (3.3e-4 à 3.6e-4).
- `auto_h10` minimisé à ρ=1.0 (0.105), symétriquement dégradé pour ρ < 1 et ρ > 1 — compromis entre
  stabilité et capacité de propagation.

---

## Synthèse des hypothèses après Phase 4

| Hypothèse | Verdict actuel |
|---|---|
| **H1** — adaptation améliore sous changement de distribution | **Soutenue** (regime_switch : novelty 0.662 vs fixed 1.146 en autonome h=50). Soutien modéré, variance élevée. |
| **H2** — régime chaotique contrôlé aide à l'exploration | **Non testable avec l'architecture actuelle**. λ_max ∈ [−0.062, −0.042] sur ρ ∈ [0.8, 1.2]. Refus de l'affirmation « chaotique » pour AURA v0.1. |
| **H3** — mémoire rapide + lente > rapide seul | **Soutenue** (no_slow_memory : ×2.5 de dégradation à h=50). Effet le plus net des deux ablations. |
| **H4** — régulation évite instabilité d'un gain trop élevé | **Non testé directement** — g_max=2.5 jamais exploré par le contrôleur (gain reste < 1.1). Tester à controller_rate ×10. |
| **H5** — bénéfices transfèrent hors Lorenz | Toujours partiel : infirmé sur sinusoids, soutenu sur regime_switch. Inchangé depuis Phase 3. |

---

## Faits chiffrés à retenir (ne pas déformer)

1. **GRU domine AURA en one-step sur les 3 tâches** (Phase 3).
2. **AURA domine GRU en autonomous h=50 UNIQUEMENT sur regime_switch** (Phase 3).
3. **Le gain adaptatif n'utilise que ~10 % de sa plage nominale** (gain_mean ∈ [0.81, 1.00]) — mécanisme sous-exploité.
4. **La mémoire lente est le composant d'AURA qui apporte le plus gros gain** (×2.5 à l'ablation).
5. **AURA v0.1 est strictement contractive** (λ_max < 0 pour tout ρ ∈ [0.8, 1.2]). Dénomination « Unstable-Recurrent » **non justifiée**.

---

## Phase 5 proposée (à valider)

### Objectifs
A. **Accéder à un régime critique/chaotique** pour pouvoir tester H2. Essayer :
   - équation simplifiée `h_{t+1} = tanh(g W h_t + U x_t)` sans mix convexe
   - g_max remonté à 4.0, controller_rate ×10, bornes [0.5, 4.0]
   - Recalcul systématique de λ_max

B. **Mieux exploiter le contrôleur** sur regime_switch. Comparer :
   - `controller_rate ∈ {0.015, 0.05, 0.15}`
   - Signaux de référence auto-calibrés (moyenne mobile de la novelty au lieu d'une
     constante codée en dur)

C. **Égaliser les paramètres** : refaire GRU avec hidden=55 (≈ 16.5 k params) pour une
   comparaison stricte vs AURA 16.6 k.

### Budget
≈ 2 h CPU. Je peux lancer au mot « go ».
