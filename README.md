# AURA — Adaptive Unstable-Recurrent Architecture

Prototype de recherche : étude d'une architecture récurrente dont le régime
dynamique est régulé de façon adaptative. **Hypothèse à tester, pas une méthode
publiée.** Ne pas présenter AURA comme une AGI ni comme une architecture supérieure.

## Question centrale
> Dans quelles conditions, et sur quelles tâches, une régulation adaptative du régime
> dynamique d'un RNN apporte-t-elle un avantage mesurable par rapport à une dynamique
> fixe, à capacité et budget comparables ?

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
