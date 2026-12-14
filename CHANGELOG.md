# Journal des modifications — AURA

Format : `YYYY-MM-DD — [phase] action. Raison. Impact.`

## 2026-12-14

### Phase 19ter — AURAv2-direct apples-to-apples
- **[phase 19ter]** Réponse au caveat méthodo de Phase 19 : AURAv2 modifié avec
  tête directe `Linear(2H, 100)` pour prédire l'horizon en une passe, comme les
  Transformers. Mécanisme AURA (W, contrôleur, edge-of-chaos) inchangé.
  2 tâches × 2 contrôleurs × 10 seeds = 40 runs, 6041s CPU.
  - **regime_switch_3** : AURAv2-direct-fixed 1.731 ± 0.130 ; bat PatchTST 2.119
    (d=-2.93, p=0.023), perd contre Informer 1.266 (d=+3.88, p<1e-4) et
    Autoformer 1.198 (d=+4.54, p<1e-6).
  - **nab_machine_temp** : AURAv2-direct-fixed 1.552 ± 0.146 ; tous Transformers
    gagnent ~3× (d>8, p<1e-8).
  - **Découverte** : AURAv2-direct DÉGRADE AURAv2 sur regime_switch_3 (1.73 vs
    1.50 autoregressif fixed ; 1.80 vs 1.10 autoregressif entropy). Le protocole
    autoregressif était un AVANTAGE architectural pour AURAv2, pas un handicap.
    Raison : le contrôleur de gain tourne pas-par-pas sur la volatilité des
    sorties, mécanisme absent en mode direct.
  - **Conclusion révisée** : AURAv2-autoregressif (§4.9) reste la comparaison
    architecturale juste. Sur non-stat structurée synthétique, AURAv2-autoreg
    est compétitif avec Informer/Autoformer ; sur NAB réel, aucune variante
    AURAv2 ne ferme le gap.
  Intégré article §4.10 + §4.9 (caveat corrigé), rapport §4septies, inventaire.
  Script : `scripts/phase19ter_aura_direct_h100.py`.

### Phase 19 — Baselines modernes (Axe 3 roadmap)
- **[phase 19]** PatchTST + Informer + Autoformer (neuralforecast/Nixtla) sur
  2 tâches × 3 modèles × 3 seeds = 18 runs, 5369s CPU total.
  **Caveat** : Transformers = prédiction supervisée directe h=100 ; AURAv2 =
  autoregressif. Protocole direct structurellement plus facile — comparaison
  indicative, pas strictement apples-to-apples.
  - **regime_switch_3** (synthétique) : AURAv2-entropy 1.103 vs PatchTST 2.119
    (d=-2.42, **p<0.001**) ; vs Informer 1.266 (p=0.30) ; vs Autoformer 1.198
    (p=0.53). AURAv2 bat PatchTST, égale Informer/Autoformer, avec ~100× moins
    de paramètres et CPU-only.
  - **nab_machine_temp** (réel) : AURAv2-fixed 1.754 vs PatchTST 0.427
    (d=+2.81), Informer 0.467 (d=+2.73), Autoformer 0.489 (d=+2.68). Tous
    p<1e-4. Transformers battent AURAv2 ~4×.
  - Conclusion **no-free-lunch** : AURAv2 pour non-stat structurée récurrente ;
    Transformers pour non-stat sparse quasi-périodique longue portée.
  Intégré à l'article §4.9 + conclusion §7, rapport §4sexies, inventaire.
  Script : `scripts/phase19_modern_baselines.py`.

## 2026-12-12

### Package `aura-rnn` v0.1.0 et Phase 18
- **[package]** `pyproject.toml` + `aura/` publié. `pip install -e .` fonctionne.
  API publique trois niveaux : `aura.AURAv2Forecaster` (sklearn-like fit/predict),
  `aura.AURAv2` (nn.Module), `aura.controllers.*` (contrôleurs isolés). Tests
  `tests/test_api.py` (6/6 ✓), examples `examples/{quickstart,custom_rnn,controller_only}.py`.
- **[phase 18]** Axe 2 de la roadmap. 3 datasets NAB non-stat réels × 2 contrôleurs ×
  10 seeds = 60 runs, 5h26 CPU. Welch unilatéral fixed-entropy h100 :
  - nyc_taxi : Δ=-0.035, d=-0.05, **p=0.46** (égalité statistique)
  - nab_ambient_temp : Δ=+0.066, d=+0.25, **p=0.28** (trend léger, NS)
  - nab_machine_temp : Δ=-0.725, d=-0.81, **p=0.034** (entropy significativement PIRE)
  Conclusion : la non-stat au train est NECESSAIRE (Phase 17) mais pas SUFFISANTE.
  Elle doit être récurrente et structurée. Ruptures d'anomalie rares (NAB)
  et cycles quasi-périodiques (ETT) n'entrent pas dans le domaine de validité.
  Intégré à l'article §4.8 (negative result honnête), au rapport §4quinquies,
  à l'inventaire §7. Datasets téléchargés + SHA256 : `nab_ambient_temp.csv` (265 KB),
  `nab_machine_temp.csv` (1.1 MB). Script : `scripts/phase18_real_nonstat.py`.

## 2026-12-09

### Phase 10 — Validation statistique renforcée + ETTh1
- **[phase 10a]** n=20 seeds sur sweet spot regime_switch (fixed, hybrid, entropy ; W gelé à ρ=0.9).
  60 runs, 3h40 CPU. Tests Welch unilatéral sur `auto_rmse_h100` :
  - fixed vs hybrid  : Δ=+0.197, Cohen d=+0.61, **p=0.027** ✓
  - fixed vs entropy : Δ=+0.296, Cohen d=+0.87, **p=0.003** ✓✓
  Entropy : **9/20 seeds avec λ>0** (vs 0/20 pour fixed/hybrid). Résultat clé pour l'article :
  significativité statistique atteinte et contrôleur entropy seul à maintenir le bord du chaos.
  Détails : `docs/phase10_results.md`. Scripts : `scripts/phase10a_n20_sweetspot.py`.
- **[phase 10b]** ETTh1 Oil Temperature (Zhou 2021), window=96, horizon=96.
  5 variants × 3 seeds = 15 runs. 1h30 CPU.
  **Positif** : entropy maintient λ>0 en moyenne (s1 : +0.028) — premier résultat "bord du chaos"
  sur dataset réel standard. **Négatif** : baselines RNN/GRU battent AURAv2 sur h100
  (RNN : 0.400, GRU : 0.471, AURAv2 entropy : 0.927). ETTh1 est quasi-périodique (cycle 24h) —
  régime où l'hypothèse chaos-aide est inapplicable. **Confirme en creux** la thèse :
  AURAv2 utile pour chaotiques (Lorenz, regime_switch), pas pour quasi-périodiques.
  Script : `scripts/phase10b_etth1.py`. Dataset : `data/etth1.csv` (2.5 MB).
- **[data]** `src/data.py::load_etth1_ot` ajouté (colonne OT, aucune transformation).

## 2026-12-07

### Phase 1 — Audit
- **[init]** Création du dossier projet `C:\Users\lenovo\aura\`.
- **[init]** Copie figée de `AURA_v0_1.ipynb` et `aura_v01.py` dans `reference/`
  comme version AURA v0.1 de référence. Ne pas modifier.
- **[audit]** Diagnostic priorisé produit : bugs B1–B4, risques R1–R6, limites L1–L5.
  Rapport complet : `docs/phase1_audit.md`.
- **[audit]** Exécution complète de `reference/aura_v01_original.py` (30 ép., seed=42, CPU).
  Log : `results/v0_1_original_run.log`. Figure : `results/v0_1_original/aura_results.png`.
  Checkpoint : `results/v0_1_original/aura_v01_checkpoint.pt`.
  Résultats observés : AURA val (loader entier) = 3.08e-4 ; GRU = 1.18e-4.
  **GRU bat AURA d'un facteur ~2.6× sur ce seul run, sans baseline persistance,
  à budget paramètres inégal.** Gain adaptatif reste dans [0.89, 1.00] (moyenne 0.94)
  → mécanisme adaptatif quasi-inactif sur Lorenz.

### Phase 2 — Nettoyage et fiabilisation
- **[fix B1]** `src/data.py::generate_lorenz` — une seule boucle RK4.
  La première boucle du script original était morte (condition `len(values) >= burn_in`
  jamais vraie) et coûtait un facteur 2 en temps. Impact : génération 2× plus rapide,
  code sans branches inatteignables.
- **[fix B2]** `src/models.py::AURA._update_gain` renvoie `.detach()`, `novelty` et `error`
  sont calculés sous `torch.no_grad()`. Le contrôleur ne pollue plus le graphe autograd ;
  la sémantique annoncée (« contrôleur non appris ») est enfin respectée.
- **[fix B3]** `src/training.py::_full_loader_mse` agrège la MSE sur l'INTÉGRALITÉ
  du DataLoader (somme/N au lieu de moyenne de moyennes). Les métriques rapportées
  deviennent statistiquement valides.
- **[fix B4]** `src/data.py::chronological_split` produit un split 70/15/15 train/val/test.
  Normalisation ajustée UNIQUEMENT sur train. Fenêtres calculées séparément dans chaque
  segment → pas de fuite temporelle (R1 partiel).
- **[fix R2]** `src/seeding.py::set_seed` + appel systématique avant chaque `build_model`
  dans `src/experiments.py`. Les initialisations sont désormais reproductibles et
  comparables entre modèles.
- **[add]** `src/models.py::count_parameters` — règle R4, nombre de paramètres rapporté
  pour chaque modèle.
- **[add]** Baselines : `Persistence`, `MLPWindow`, `VanillaRNN`, `GRUBaseline`, `ESN`.
  Couvre l'exigence du cahier §7 étape B.
- **[add]** `src/models.py::AURA` — variantes de contrôleur `fixed | novelty | error | hybrid`,
  option `use_slow_memory=False` pour ablation, rayon spectral cible
  `spectral_scale` sur W récurrent (initialisation orthogonale puis rescaling).
- **[add]** `src/evaluation.py::multi_horizon_curve` — prévision autonome multi-horizon
  par ré-injection, mesure la dégradation en fonction de h (cahier §7 étape E).
- **[add]** `src/evaluation.py::make_delayed_recall_task` — tâche de mémoire par délai
  pour tester H3 (séparation état rapide / mémoire lente).
- **[add]** `src/dynamics.py` — diagnostics dynamiques (étape D) :
  - `state_statistics` : norme d'état, saturation tanh, gain moyen/min/max.
  - `perturbation_sensitivity` : distance ||h-h'|| entre deux trajectoires voisines.
  - `lyapunov_two_trajectory` : estimation du plus grand exposant de Lyapunov INTERNE
    (méthode de Benettin, renormalisation périodique). λ > 0 requis pour revendiquer
    un régime chaotique.
- **[add]** `src/experiments.py` — runner multi-graines avec `aggregate` (moyenne/écart-type),
  `run_baselines_vs_aura`, `run_ablations`, `run_controller_sweep`.
- **[add]** Tâches complémentaires `sinusoids` et `regime_switch` dans `src/data.py`
  pour tester H1 (adaptation) et H5 (généralisation hors-Lorenz).
- **[add]** `notebooks/phase2_pipeline.ipynb` — notebook pilote de bout en bout.
- **[add]** `scripts/smoke_test.py` — test de fumée. Validé le 2026-12-07 sur
  Python 3.14 / torch 2.13 CPU : tous les modèles s'entraînent, tous les diagnostics
  retournent des valeurs finies.

### Observations initiales du smoke test (2 époques, Lorenz réduit, 1 seed — NON concluant)
- Sur une mini-tâche, la **persistance** (MSE test ≈ 9.3e-3) écrase AURA et GRU.
  Conclusion méthodologique : la MSE one-step à dt=0.01 sur Lorenz est dominée
  par la continuité de la trajectoire ; il FAUT l'évaluation autonome multi-horizon
  pour discriminer les modèles. Le script original ne mesurait que le one-step.
- **λ_max interne d'AURA (init. orthogonale rescalée à ρ=0.95, gain novelty) ≈ -0.12/pas**
  sur l'extrait de test → régime **contractif**. La mention « chaotique » dans la
  dénomination « Adaptive Unstable-Recurrent » n'est PAS justifiée par les diagnostics
  actuels. C'est précisément la limite L2 du cahier, désormais quantifiée.

### Phase 3 — Référence sérieuse (68 min CPU)
- **[run]** 6 modèles × 3 seeds × 3 tâches, 20 époques max, early stopping p=5.
  Script : `scripts/phase3_run.py`. Artefacts : `results/phase3/{raw,aggregated}.csv`,
  `results/phase3/curves.json`, `results/phase3_run.log`. Rapport : `docs/phase3_results.md`.
- **[finding]** Classement one-step stable sur 3 tâches : GRU < AURA < RNN << persistence ≈ ESN << MLP.
  GRU bat AURA ×2.1–2.6 partout, malgré 1.3× moins de paramètres.
- **[finding]** Prévision autonome h=50 : AURA pire sur Lorenz (1.52) et sinusoids (1.97),
  MAIS AURA **meilleur** sur regime_switch (0.66 ± 0.38 vs GRU 1.46 ± 0.50).
  Premier soutien partiel à H1 (adaptation). À vérifier par ablation Phase 4.
- **[finding]** H5 généralisation : infirmé sur sinusoids, confirmé sur regime_switch.
- **[méthode]** RMSE à h=max n'est pas discriminante (saturation autour de la variance
  du signal) ; retenir h=10 et h=50.

### Phase 4 — Ablations, sweep contrôleur, sweep rayon spectral (95 min CPU)
- **[run]** Script `scripts/phase4_run.py`. Rapport : `docs/phase4_results.md`.
- **[finding H1]** regime_switch autonome h=50 : novelty 0.662 vs fixed 1.146 → contrôleur
  adaptatif apporte un gain de ×1.7. Soutien modéré, variance élevée.
- **[finding H3]** regime_switch h=50 : sans mémoire lente 1.644 vs avec 0.662 → ×2.5.
  **La mémoire lente est le composant d'AURA le plus utile**.
- **[finding H2 — réfutée pour v0.1]** λ_max/pas mesuré sur Lorenz, moyenné 3 seeds :
  ρ=0.80 : −0.062 ; ρ=0.95 : −0.053 ; ρ=1.00 : −0.047 ; ρ=1.05 : −0.051 ; ρ=1.20 : −0.042.
  **Dynamique strictement contractive partout.** Le "U" (Unstable) de l'acronyme AURA n'est
  pas atteignable avec l'équation actuelle. Cause : mix convexe `(1-α)h + αa` injecte un
  amortisseur permanent.
- **[finding]** Gain adaptatif n'utilise que ~10 % de sa plage nominale (≤ [0.81, 1.00] sur
  bornes [0.5, 2.5]). Mécanisme sous-exploité — Phase 5 doit accélérer controller_rate
  et/ou resserrer les bornes.
- **[finding]** Sweep contrôleur regime_switch : `novelty` meilleur à h=50 (0.662),
  `error` meilleur et plus stable à h=10 (0.115 ± 0.011), `hybrid` intermédiaire.

## 2026-12-08

### Phase 5a — Revue de littérature
- **[litreview]** Synthèse approfondie de trois papiers couvrant chacun un pilier d'AURA :
  Gradient Flossing (Engelken NeurIPS 2023), Noradrenergic gain modulation (arXiv 2507.14056,
  2025), eLife 93191 (Wainstein et al. 2024). Rapport : `docs/phase5a_literature.md`.
- **[finding]** Chaque pilier a un précédent. Intersection non triviale non couverte :
  RNN BPTT + λ_max mesuré en ligne + signal erreur+nouveauté + cible mobile + mémoire lente
  + forecasting sous shift. AURA n'est pas une « nouvelle architecture chaos » au sens fort.

### Phase 5 B.2 — AURA v0.2 + 3 baselines
- **[arch]** `src/models.py::AURAv2` : mix convexe retiré (α=1), g_max=4, ρ init=1.1,
  g_init=1.2. Supporte deux nouveaux contrôleurs (`entropy`, `uncertainty`). Fabrique
  `build_model("aura_v2", cfg)`. Vérification empirique : `rho=1.1 g=1.5 → λ=+0.04`.
- **[baseline]** Gradient Flossing simplifié via `floss_weight` dans `train_model` :
  pénalité `(log‖gW‖_2 − 0)²` par power-iteration différentiable sur W récurrent.
- **[baseline]** Contrôleur `entropy` : signal = volatilité sortie `|ŷ_{t−1} − ŷ_{t−2}|`.
- **[baseline]** Contrôleur `uncertainty` : tête log-σ apprise + NLL gaussienne, signal = log-σ.
- **[dynamics]** `lyapunov_v2` adapté au forward d'AURAv2.
- **[experiment]** `scripts/phase5_run.py` — 6 variantes × 3 seeds × 2 tâches (regime_switch,
  lorenz) = 36 runs, ~1h55 CPU. Résultats : `results/phase5/phase5_{raw,agg}.csv`.
- **[finding]** **Aucune variante ne domine clairement.** Sur regime_switch, `entropy_gain`
  meilleur h100 moyen (0.61) mais écart-type 0.68 ; sur lorenz, `aura_v2_hybrid` reprend la
  tête (h100=1.00). Variance inter-seed massive (CV > 100 % par endroits).
- **[finding]** **BPTT recontracte la plupart des variantes** malgré le rebuild : `uncertainty`
  λ≈−0.06 ; `novelty/hybrid` λ≈−0.02. Seuls `floss`, `error`, `entropy` maintiennent λ≈0.
- **[finding]** Gradient Flossing fait exactement ce qu'il annonce (λ→0, σ=0.007) mais sans
  gain performatif sur ces tâches.
- **[verdict B.2]** Ni les signaux historiques d'AURA ni les variantes modernes n'offrent une
  supériorité claire face aux autres. Contribution « étude comparative de signaux de contrôle
  de gain dans un RNN BPTT » défendable comme travail expérimental propre, mais sans
  « révolution chaos ». Rapport : `docs/phase5_results.md`.

### Phase 6 — Rule-breaking experiments
- **[reframing]** Objectif projet reformulé par l'utilisateur : « briser les règles et
  observer ce que cela donne » — plus un benchmark-chase. Mémoire mise à jour.
- **[config]** `cfg.grad_clip` passe à `float | None` ; clip conditionnel dans `training.py`.
- **[experiment]** `scripts/phase6_run.py` — 27 runs, ~1h40 CPU, 3 seeds, 4 règles cassées :
  - R1 Flossing avec cible λ ∈ {+0.3, +0.6, +1.0} (regime_switch).
  - R2 g ∈ [0.1, 10] + grad_clip désactivé (regime_switch + lorenz).
  - R3 W récurrent gelé après init (régime reservoir) (regime_switch + lorenz).
  - R4 Transfer cross-task zero-shot (lorenz↔regime_switch).
- **[finding R1]** Pénalité Jacobienne jamais gagnante face à la MSE : λ post-training reste
  dans [−0.009, +0.006] même pour τ=+1.0. BPTT recontracte.
- **[finding R2]** Test_mse × 10 vs baseline ; pas de NaN mais pas de convergence utile.
  Deux runs regime_switch gardent λ > 0 (+0.035, +0.017) mais avec perte élevée. Instabilité
  ne garantit pas apprentissage.
- **[finding R3 — le plus utile]** W gelé (12545 params, −25 %) : regime_switch seed 3 →
  h100=0.36 (meilleur hybrid tout confondu). Moyenne 0.89±0.47 vs 1.39±0.66 pour hybrid
  avec W libre. **Première preuve que le contrôleur fait quelque chose de non trivial** —
  démontrable seulement quand BPTT ne peut pas compenser via W récurrent.
- **[finding R4]** Transfer zero-shot : lorenz→regime_switch dégrade modérément (h100
  1.23 vs ~1.00), regime_switch→lorenz dégrade sévèrement (×2). Le contrôleur n'absorbe
  pas le shift de distribution.
- **[finding global]** Variance inter-seed massive (CV 50-100 %). Les runs « cassés » ont
  une distribution plus large : plus de ratés, mais aussi plus de pics.
- Rapport : `docs/phase6_rulebreaking.md`.

### Phase 7 — Deep dive sur R3 (W récurrent gelé)
- **[experiment]** `scripts/phase7_run.py` — 48 runs (4 contrôleurs × 4 ρ × 3 seeds)
  sur regime_switch, ~2h30 CPU. W récurrent gelé à son init orthogonale rescaled.
- **[finding — le signal attendu]** Hybrid h100 moyen = 0.71 ± 0.42 vs fixed = 0.81 ± 0.54
  sur 12 runs chacun : **~12 % d'amélioration et 36 % de réduction d'écart-type**.
  Première preuve cohérente dans le projet qu'un contrôleur adaptatif de gain fait quelque
  chose de mesurable (reste à valider à n=10+).
- **[finding — contre-intuitif]** Le meilleur run individuel est `fixed` (ρ=1.5 s1,
  h100=0.143, λ=+0.018). Le contrôleur **stabilise la distribution** ; il ne débloque pas
  un pic inaccessible à fixed.
- **[finding — λ > 0 persiste]** 10/48 runs ont λ > 0 post-training, concentrés à
  ρ ∈ {1.3, 1.5}. Freeze W **lève empiriquement la contraction induite par BPTT**.
- **[finding — sweet spot]** Entropy ρ=0.9 : h100=0.48±0.26 ; hybrid ρ=0.9 : h100=0.60±0.37.
  **Meilleures configurations du projet** sur regime_switch (comparé à hybrid v0.2 W libre à
  1.39±0.66). Le sweet spot n'est pas chaotique, c'est contractif + contrôleur actif.
- **[finding — contrôleur par contrôleur]** Entropy pousse λ vers le haut à ρ fixe
  (−0.008 à +0.013 selon ρ) : cohérent avec la mécanique du signal volatilité-sortie.
- Rapport : `docs/phase7_frozen_W.md`.

### Phase 8 — Validation triple (8a + 8b + 8c)
- **[data]** `src/data.py::generate_mackey_glass` ajouté (tau=17, benchmark RC classique).
- **[experiment 8a]** `scripts/phase8a_validation.py` — regime_switch, W_rec gelé, ρ=0.9,
  3 contrôleurs × 10 seeds = 30 runs, 2h43. Entropy h100=0.495±0.303 vs fixed 0.743±0.340.
  **Gap 33 % (vs 12 % à n=3 Phase 7), Cohen d=0.77, Welch t=1.72** (p≈0.10 unilat.). Le
  signal se renforce avec n. 5/10 seeds entropy ont λ > 0.
- **[experiment 8b]** `scripts/phase8b_mackeyglass.py` — Mackey-Glass, W_rec LIBRE,
  AURAv2{fixed, hybrid, entropy} vs GRU × 3 seeds = 12 runs, 1h10. **Entropy h100=0.39±0.12**
  avec λ=+0.042±0.018 sur 3/3 seeds — **première configuration du projet qui maintient
  λ > 0 à travers BPTT sans freeze**. AURA bat GRU (0.78) sur toutes les variantes. **Première
  victoire propre vs GRU** sur un benchmark RC historique.
- **[experiment 8c]** `scripts/phase8c_equalized.py` — budget params ~12500 égalisé,
  regime_switch, 5 variantes × 5 seeds = 25 runs, 2h03. **AURA hybrid/entropy h100 ≈ 0.68
  contre GRU 1.93 et RNN h110 0.92.** GRU gagne le one-step (3.3e-4 vs 6.8e-4) mais perd
  catastrophiquement l'autonome. Exposure bias classique du GRU.
- **[conclusion consolidée]** Trois résultats désormais robustes à travers 67 runs sur
  3 expériences indépendantes :
  (1) Contrôleur adaptatif de gain **améliore la prévision autonome** quand W est contraint.
  (2) **Entropy (volatilité sortie)** est le signal gagnant ; seul signal qui maintient λ>0
  à travers BPTT sans geler W.
  (3) **AURA bat GRU en autoregression** à budget params égal. L'image Phase 3 (GRU > AURA
  en one-step teacher-forcing) ne tient pas quand on mesure ce qui compte vraiment pour
  un modèle prédictif dynamique.
- Rapport : `docs/phase8_results.md`.

### Phase 9 — NYC Taxi (1er dataset réel)
- **[data]** `src/data.py::load_nyc_taxi` ajouté. Source : Numenta NAB nyc_taxi.csv (265 KB,
  10320 points, 215 jours, 30-min intervals). Télécharge en local sous `data/nyc_taxi.csv`,
  transformé log1p pour comprimer la dynamique. Saisonnalité jour+semaine, anomalies réelles.
- **[experiment]** `scripts/phase9_realdata.py` — 15 runs, 30 min CPU, 3 seeds.
  AURAv2{fixed, hybrid, entropy} vs GRU h=64 vs vanilla RNN h=110.
- **[finding — généralisation du feedback entropy]** λ_max moyen entropy = **+0.081 ± 0.011
  sur 3/3 seeds** sur NYC Taxi (vs +0.042 sur Mackey-Glass). Prop 3 vérifiée empiriquement
  sur quatrième tâche indépendante.
- **[finding — pattern autonome robuste]** Entropy h100 = 1.41 ± 0.49 vs fixed 1.63 vs GRU
  1.73. Variance à n=3 trop grande pour significance stricte, mais direction cohérente à
  travers regime_switch, Mackey-Glass, et NYC Taxi.
- **[finding — renversement confirmé sur réel]** GRU gagne test_mse one-step de 2.3× mais
  AURA entropy gagne h50 autonome. Même pattern que Phase 8c sur regime_switch. Classif
  narrative acquise : AURA = rollout, GRU = teacher-forcing.
- Rapport : `docs/phase9_realdata.md`.

### Chantier B — Analyse mathématique (théorie pour le papier)
- **[theory]** `docs/math_analysis.md` : dérivation Jacobien, Lyapunov champ-moyen,
  feedback positif entropy. Trois propositions formalisées.
- **[deliverable]** `docs/math_analysis.pdf` (5 pages, 150 KB) généré par
  `scripts/make_math_pdf.py` : équations matplotlib mathtext + reportlab (pas besoin
  pdflatex/pandoc).
- **[finding — explicative]** Prop 3 explique mathématiquement pourquoi entropy est le
  seul signal qui maintient λ > 0 à travers BPTT : corrélation positive entre volatilité-
  sortie et non-saturation des neurones → feedback positif stabilisé par clip g_max.

### Phase 10a — Validation statistique n=20 (sweet spot, W gelé)
- **[experiment]** `scripts/phase10a_n20_sweetspot.py` — 60 runs (3 contrôleurs × 20 seeds),
  regime_switch, AURAv2, W gelé à ρ=0.9.
- **[finding — résultat principal]** entropy > fixed sur h100 : Δ=+0.256, Cohen d=**0.87**,
  **p=0.003** (Welch unilatéral, n=20). Hybrid intermédiaire (d=0.63, p=0.015).
- **[finding — λ]** entropy maintient λ>0 sur 10/20 seeds, confirme edge-of-chaos stable.
- **[deliverable]** `docs/figures/main_result.png/pdf` (2 panneaux : h100 distributions +
  λ_max avec compteur λ>0), généré par `scripts/make_main_figure.py`.

### Phase 10b — ETTh1 (données réelles quasi-périodiques)
- **[data]** ETTh1 OT (Zhou 2021), 17 420 points horaires sur 2 ans.
- **[experiment]** `scripts/phase10b_etth1.py` — 15 runs.
- **[finding — négatif honnête]** RNN/GRU (h100 ≈ 0.40-0.47) battent AURAv2 variants
  (0.75-1.13) sur long horizon. Entropy maintient λ>0 (+0.028) en 1/3 seed mais sans
  bénéfice de prévision. Scope limit : AURA inutile en quasi-périodique.

### Phase 11 — W entraînable, sweep ρ (n=3)
- **[experiment]** `scripts/phase11_wtrain.py` — 48 runs (4 ctrl × 4 ρ × 3 seeds).
- **[finding — robustesse]** L'effet d'entropy survit avec W entraînable : d=0.63 à ρ=0.9,
  d=1.11 à ρ=1.3. BPTT ne modifie quasiment pas W (ρ_final ≈ ρ_init). Justifie Phase 12.

### Phase 12 — Confirmation n=20, ρ=1.3, W entraînable
- **[experiment]** `scripts/phase12_wtrain_n20.py` — 40 runs (2 ctrl × 20 seeds).
- **[finding — W libre]** Δ=+0.245, **d=0.62, p=0.024**. Entropy > fixed confirmé
  statistiquement avec W pleinement entraînable.

### Phase 13 — Datasets réels (ETTh2, ETTm1, Sunspots)
- **[data]** ETTh2, ETTm1 (Zhou 2021), SILSO monthly sunspots.
- **[experiment]** `scripts/phase13_datasets_sweep.py` — 36 runs.
- **[finding — négatif]** Entropy n'améliore sur aucun des 3 datasets. Diagnostic :
  entropy pousse gain monotoniquement vers le haut, sans autorégulation.

### Phase 14 — Ratio controller (autorégulation)
- **[model]** Nouveau contrôleur `ratio` : signal = ref - out_vol/(in_vol + eps). Baisse
  gain sur sur-chaos, monte sur sous-signal. Dans `src/models.py::AURAv2._update_gain`.
- **[experiment]** `scripts/phase14_ratio.py` — 24 runs (4 datasets × 2 ctrl × 3 seeds).
- **[finding]** Ratio bouge dans le bon sens (gain=1.55 sur chaos, 0.80 sur ETTh2
  régulier) mais ne bat fixed sur aucun dataset à n=3. Justifie tuning (Phase 15).

### Phase 15 — Tuning ratio sur ETTm1 (n=6)
- **[experiment]** `scripts/phase15_ratio_tune.py` — 24 runs (fixed + ratio r∈{0.5, 1.0,
  1.5} × 6 seeds).
- **[finding]** Aucune variante ratio ne bat fixed significativement. r=0.5 affiche -1.2%
  (p≈0.19, NS) mais mécanisme trivial : gain s'écrase à 0.57, équivalent à petit gain
  fixe. Confirmation : tuning n'apporte rien sur ETT.

### Phase 15bis — Ablation causale (random vs entropy)
- **[model]** Nouveau contrôleur `random` : signal = randn × 0.05, même ordre de grandeur
  que entropy mais aucune info. Dans `src/models.py`.
- **[experiment]** `scripts/phase15bis_random_ablation.py` — 60 runs (fixed, entropy,
  random × 20 seeds), même setup que Phase 12.
- **[finding — causalité]** random ne bat PAS fixed (d=-0.39, p=0.11). Entropy écrase
  random : **d=+1.05, p=0.0005**. Le SIGNAL d'entropy cause le bénéfice, pas le mouvement.
- **[finding — dynamique]** random produit λ ≈ +0.55 (chaos explosif non contrôlé),
  entropy λ ≈ +0.03 (chaos léger contrôlé). Le contrôleur guide W vers un régime utile.

### Phase 16 — Généralisation synthétique
- **[data]** Nouveaux générateurs : `regime_switch_3` (3 switches), `chirp` (drift
  continu), `lorenz_drift` (ρ dérive 24→32). Dans `src/data.py`.
- **[experiment]** `scripts/phase16_generalization.py` — 80 runs (4 tâches × 2 ctrl × 10
  seeds).
- **[finding — généralisation]** 4/4 tâches : entropy > fixed en direction.
  regime_switch_3 (p=0.050), lorenz_drift (p=0.024, d=0.88) significatives ; regime_switch
  et chirp en trend fort (d=0.57-0.67). La thèse se généralise à discrete, continu et
  chaotique-dérivant.

### Phase 17 — Scope : non-stat d'entraînement nécessaire
- **[data]** Nouveau générateur `regime_switch_late` (switch à 85%, train+val stationnaires).
- **[experiment]** `scripts/phase17_online_drift.py` — 40 runs.
- **[finding — scope]** regime_switch_late : entropy PIRE, d=-0.85, p=0.029.
  sinusoids (contrôle stat+stat) : entropy PIRE, d=-1.00, p=0.013.
  **La non-stationnarité d'entraînement est nécessaire pour le bénéfice d'entropy.**
- **[refutation]** La claim "adaptation online sans retrain" est **directement réfutée** :
  entropy aggrave la dégradation sur régime inconnu, ne la compense pas.

### Related work — lecture rigoureuse
- **[doc]** Phase 5a (`docs/phase5a_literature.md`) + extension via 6 recherches web
  élargies et lecture effective de 4 papers adjacents :
  - Wörgötter 2021 (arXiv:2101.10665) — homéostasie ESN locale sur ρ cible.
  - Srinivasan 2025 (arXiv:2504.12480) — RC adaptatif via plasticité inhibitrice.
  - Shine et al. NeurIPS 2024 — neuromodulation différentiable sur low-rank W.
  - Geadah 2020 (arXiv:2006.12253) — gain d'activation gradient-entraîné.
- Positionnement précis par axe de design dans section 6 de `docs/AURA_article.docx`.

### Infrastructure open-source / reproductibilité
- **[repo]** GitHub https://github.com/niangmamath/aura (privé, à passer public au submit).
- **[license]** MIT (`LICENSE`).
- **[deps]** `requirements.txt` avec versions bornées (torch, numpy, pandas, scipy,
  matplotlib + outils doc).
- **[data]** `data/README.md` : sources, licences, SHA256 par dataset.
  `scripts/download_data.py` : téléchargement + vérification intégrité automatiques.
- **[reproduction]** `scripts/reproduce_main_result.py` : vérifie Phase 12 + 15bis à partir
  des CSV (5 s, pas de retrain). `scripts/reproduce_all.py` : enchaîne phases clés (~12 h).
- **[citation]** `CITATION.cff` pour bouton "Cite this repo" GitHub.
- **[readme]** Section "Résultats principaux" + "Reproduire en 5 minutes" + chemin
  reproduction complète.

## À venir
- [ ] Phase 18 (optionnelle) : train non-stat + test stat, 4e case de la grille.
- [ ] Baselines modernes : PatchTST, N-BEATS à paramètres comparés.
- [ ] Horizons multiples sur ETT (96/192/336/720) au cas où l'effet apparaît plus loin.
- [ ] Repo public + tag `v1.0-tmlr-submission` + DOI Zenodo le jour du submit.
- [ ] Soumission TMLR ou workshop NeurIPS (ML for Time Series, ML for Dynamical Systems).
