# Phase 3 — Référence sérieuse : baselines vs AURA (multi-seed, multi-tâche)

Date : 2026-12-07
Durée totale : 4 088 s (68 min) sur CPU
Setup : 6 modèles × 3 seeds × 3 tâches, 20 époques max, early stopping (patience=5)
Config complète : `results/phase3/config.json`
Données brutes : `results/phase3/raw.csv`, `curves.json`, `aggregated.csv`
Log : `results/phase3_run.log`

---

## 1. Tableaux agrégés (moyenne ± écart-type sur 3 seeds)

### 1.1 Lorenz (chaotique, dt=0.01)

| Modèle | params | test MSE (one-step) | auto RMSE h=10 | auto RMSE h=50 | auto RMSE h=100 |
|---|---:|---|---|---|---|
| persistence |      0 | 2.66e-3 ± 0 | 0.522 ± 0.009 | 1.306 ± 0.042 | 1.198 ± 0.070 |
| mlp         |  8 385 | 3.37e-1 ± 3e-6 | 0.803 ± 0.077 | 1.015 ± 0.091 | 1.207 ± 0.052 |
| rnn (tanh)  |  4 353 | 6.00e-4 ± 6e-5 | 0.163 ± 0.014 | 0.522 ± 0.065 | 1.135 ± 0.111 |
| **gru**     | 12 929 | **1.46e-4 ± 7e-6** | **0.108 ± 0.005** | 0.581 ± 0.062 | 1.387 ± 0.233 |
| esn         |    257 | 2.34e-3 ± 3e-4 | 0.184 ± 0.038 | 0.843 ± 0.452 | 1.516 ± 0.276 |
| aura        | 16 641 | 3.76e-4 ± 3e-5 | 0.174 ± 0.023 | **1.521 ± 0.033** | 1.429 ± 0.165 |

### 1.2 Sinusoids (3 sinusoïdes incommensurables, non chaotique)

| Modèle | params | test MSE | auto h=10 | auto h=50 | auto h=100 |
|---|---:|---|---|---|---|
| persistence |      0 | 1.92e-3 ± 0 | 0.450 ± 0.035 | 1.343 ± 0.086 | 1.547 ± 0.020 |
| mlp         |  8 385 | 3.52e-1 ± 7e-6 | 0.808 ± 0.097 | 1.206 ± 0.052 | 1.660 ± 0.096 |
| rnn         |  4 353 | 8.53e-4 ± 8e-5 | 0.256 ± 0.032 | **1.105 ± 0.031** | 1.183 ± 0.146 |
| **gru**     | 12 929 | **2.74e-4 ± 1e-5** | **0.157 ± 0.016** | 1.560 ± 0.022 | 1.387 ± 0.276 |
| esn         |    257 | 2.66e-3 ± 3e-4 | 0.271 ± 0.029 | 1.325 ± 0.093 | 1.375 ± 0.154 |
| aura        | 16 641 | 5.79e-4 ± 6e-5 | 0.217 ± 0.034 | **1.972 ± 0.074** | 1.808 ± 0.170 |

### 1.3 Regime switch (fréquence doublée à mi-parcours, test H1)

| Modèle | params | test MSE | auto h=10 | auto h=50 | auto h=100 |
|---|---:|---|---|---|---|
| persistence |      0 | 3.19e-3 ± 0 | 0.545 ± 0.044 | 1.917 ± 0.242 | 0.639 ± 0.065 |
| mlp         |  8 385 | 7.14e-1 ± 6e-7 | 1.416 ± 0.085 | 1.548 ± 0.119 | 0.417 ± 0.022 |
| rnn         |  4 353 | 1.07e-3 ± 3e-5 | 0.203 ± 0.046 | 0.905 ± 0.293 | 1.000 ± 0.269 |
| gru         | 12 929 | **3.25e-4 ± 8e-5** | 0.129 ± 0.017 | 1.461 ± 0.497 | 1.847 ± 0.466 |
| esn         |    257 | 2.51e-3 ± 3e-4 | 0.189 ± 0.025 | 1.399 ± 0.135 | 1.756 ± 0.213 |
| **aura**    | 16 641 | 6.53e-4 ± 3e-5 | **0.124 ± 0.050** | **0.662 ± 0.376** | **0.872 ± 0.221** |

---

## 2. Lecture des résultats

### 2.1 One-step : AURA ne bat GRU sur aucune tâche
Sur les 3 tâches, l'ordre est le même : **GRU < AURA < RNN < {persistence, ESN} < MLP**.
GRU bat AURA d'un facteur 2.1–2.6×. Ce résultat est stable sur 3 seeds (écarts
très inférieurs aux écarts entre modèles). Il **confirme** l'observation de
Phase 1 (seed unique) et **réfute** l'intuition initiale : à budget comparable
et sur ces tâches, AURA v0.1 n'offre aucun gain en prédiction one-step.

Nuance paramètres : AURA a 16 641 params vs GRU 12 929 (×1.3), donc AURA perd
avec plus de capacité. Un GRU réduit à hidden=55 aurait ≈ 16 500 params et
battrait probablement AURA d'autant plus nettement.

### 2.2 Autonomous forecasting : AURA est médiocre… sauf sur `regime_switch`
Prévision multi-horizon par ré-injection des prédictions :

- **Horizon court (h=10)** : GRU reste premier sur Lorenz et sinusoids. Sur
  regime_switch, AURA et GRU sont au coude à coude (0.124 vs 0.129).
- **Horizon moyen (h=50)** : **AURA est le PIRE modèle sur Lorenz et sinusoids**
  (1.52 et 1.97, au-dessus de persistance). Mais sur regime_switch, **AURA
  devient le MEILLEUR** (0.66), battant GRU (1.46) et RNN (0.91).
- **Horizon long (h=100)** : les classements sont bruités parce que RMSE sature
  autour de la variance intrinsèque du signal (≈ 1). Métrique peu discriminante.

### 2.3 Fait central à retenir
> Sur `regime_switch` — la seule tâche qui simule un changement de distribution
> interne à la série — AURA domine franchement en prévision autonome h=50
> (0.66 ± 0.38 vs GRU 1.46 ± 0.50 et persistance 1.92 ± 0.24).

C'est le premier **soutien empirique partiel** à H1 (adaptation) du cahier.
Il reste à vérifier en Phase 4 (ablation : AURA avec contrôleur `fixed` vs
`novelty`) que c'est bien le contrôleur adaptatif qui produit ce gain, et non
simplement la structure récurrente d'AURA.

### 2.4 Mises en garde méthodologiques importantes
- **RMSE h=100 n'est pas fiable** : sur regime_switch, persistance (0.639) et
  MLP (0.417) paraissent champions parce qu'ils convergent vers une constante
  proche de la moyenne du signal. Prendre h=10 et h=50 comme métriques
  discriminantes.
- **MLP one-step est catastrophique** (MSE ≈ 0.35) parce qu'il prédit UNE
  valeur pour la fenêtre entière (choix d'implémentation volontaire pour
  rester comparable à l'évaluation séquentielle). À débattre : un MLP qui
  prédit uniquement le dernier pas serait plus équitable.
- **ESN** entraîne seulement 257 paramètres (readout linéaire sur réservoir
  de 256 neurones fixes) et atteint un one-step MSE comparable à persistance
  mais une autonomous RMSE h=10 compétitive avec RNN. Rapport perf/paramètres
  à ne pas sous-estimer.

---

## 3. Verdict partiel sur les hypothèses

| Hypothèse | Statut après Phase 3 |
|---|---|
| H1 — adaptation améliore sous changement de distribution | **Soutien partiel** (regime_switch, h=50 autonome). À vérifier par ablation Phase 4. |
| H2 — régime critique/chaotique aide à l'exploration | **Pas testable encore** — λ_max < 0 mesurée en Phase 2, AURA n'est pas dans ce régime. |
| H3 — état rapide + mémoire lente > état rapide seul | **Pas testé** — ablation à faire Phase 4. |
| H4 — régulation évite l'instabilité d'un gain trop élevé | **Pas testé** — balayage gain fixe à faire Phase 5. |
| H5 — bénéfices transfèrent hors Lorenz | **Infirmé** sur sinusoids, **confirmé** sur regime_switch. |

---

## 4. Décisions pour Phase 4

1. **Ablation prioritaire** : AURA `novelty` vs AURA `fixed` sur **regime_switch**.
   Si AURA `fixed` fait aussi bien, le bénéfice n'est pas dû au contrôleur mais
   à l'architecture.
2. **Ablation mémoire lente** (H3) sur les 3 tâches.
3. **Balayage `controller`** ∈ {fixed, novelty, error, hybrid} sur regime_switch —
   l'erreur de prédiction pourrait être un meilleur signal que la nouveauté
   d'entrée, qui ne voit pas la tâche.
4. **Balayage `spectral_scale`** ∈ {0.8, 0.95, 1.0, 1.05, 1.2} pour cartographier
   le passage contractif → critique → expansif de λ_max et tester H2.
5. Ignorer la métrique RMSE h=max dans les rapports suivants (artefact de saturation).

---

## 5. Honnêteté scientifique

Sur cette première passe multi-seed, **AURA v0.1 n'est pas meilleure que GRU
sur deux tâches sur trois, perd nettement en one-step partout, et surpasse
GRU uniquement sur l'autonomous h=50 d'une tâche à changement de distribution**.
C'est un résultat exploitable : il circonscrit où, précisément, l'adaptation
pourrait valoir quelque chose. Il ne justifie **aucune** affirmation générale
de supériorité. Toute communication ultérieure doit refléter ce verdict.
