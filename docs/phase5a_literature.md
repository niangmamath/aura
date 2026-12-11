# Phase 5a — Revue de littérature ciblée (option B)

Date : 2026-12-07
Objectif : savoir si l'intuition d'AURA — « RNN avec contrôleur de régime dynamique piloté
par signaux de tâche, λ_max mesurable, mémoire lente » — est déjà couverte, et par quoi
précisément.

Trois papiers clés lus avec le niveau de détail disponible (un bloqué par anti-bot,
reconstitué via PMC + eLife reviews ; un PDF binaire, informations du résumé public
et de search snippets ; un lu en détail via arXiv HTML).

---

## 1. Noradrenergic gain modulation (arXiv 2507.14056, v2 2026)

**Architecture** : MLP feedforward (MNIST 400-400 ReLU, ou ResNet-18 réduit). **Pas un RNN.**
**Modulation** : gain par neurone `g_i(t)` qui multiplie les poids entrants : `W_ij = g_i · w_ij`.
Sur ResNet-18, limité à la couche de sortie.
**Signal pilote** : **entropie du softmax** `H(y)` (contradiction interne dans le papier :
section 2.1 parle de ‖∇_g L‖, mais algorithme = entropie).
**Deux timescales** : `g(t+1) = γ g(t) + (1−γ) g₀ + η H(y)`, avec γ=0.9. g₀ tonique,
g−g₀ phasique. **Décomposition analytique** d'une seule matrice effective, pas deux
poids entraînés séparément.
**λ_max / rayon spectral** : **ni mesurés ni ciblés**. Le λ de l'appendice B est une
courbure hessienne, pas un Lyapunov.
**Tâches** : joint training sur Split MNIST, Split CIFAR-10, Split mini-ImageNet, Rotated MNIST,
Domain CIFAR-100. Petit buffer replay seulement en annexe.
**Baselines** : SGD, MSGD, Adam, ablation sans gain, oracles de reset momentum. 5 seeds.

**Recouvrement avec AURA** : contrôleur piloté par un signal d'incertitude, gain adaptatif,
deux timescales conceptuelles, baselines solides.
**Écarts** : pas de RNN, pas de récurrence, pas de λ_max mesuré, signal = entropie
(pas erreur ni nouveauté), pas de mémoire lente séparée, distribution shift = tâches
discrètes connues. **Ne couvre PAS AURA.**

---

## 2. Gain neuromodulation mediates perceptual switches (eLife 93191, Wainstein et al. 2025)

**Architecture** : **RNN entraîné**, tâche de catégorisation perceptive (images bistables).
**Modulation** : gain scalaire du RNN modulé **dynamiquement par l'incertitude de classification**
(entropie de sortie).
**Résultat** : *« a higher gain accelerated perceptual switching by transiently destabilising
the network's dynamical regime in periods of maximal uncertainty »*. *« the energy landscape
derived from the dynamics of the RNN flattens as a function of gain »*.
**Analyse dynamique** : vitesse de la trajectoire basse-dimension, aplatissement du paysage
d'énergie. **Qualitatif / géométrique, pas de λ_max rapporté.**
**Signal pilote** : **incertitude seule** (pas d'erreur de prédiction, pas de nouveauté d'entrée).
**Mémoire lente** : non mentionnée.
**Tâche** : bistabilité perceptive, pas de distribution shift ni prévision temporelle.

**Recouvrement avec AURA** : RNN entraîné, gain dynamique, lien explicite gain → stabilité,
intention de « déstabiliser » la dynamique.
**Écarts** : signal = incertitude (pas erreur + nouveauté), tâche perceptive bistable
(pas prévision autonome), pas de λ_max mesuré ni ciblé, pas de mémoire lente. C'est
**le plus proche conceptuellement** d'AURA, mais sur une autre tâche et sans λ_max.

---

## 3. Gradient Flossing (Engelken NeurIPS 2023)

Lecture du PDF bloquée (binaire non extrait). Informations croisées du search Phase 5
(Phase 4 docs) et de l'article de synthèse Biologically Plausible Learning 2024 :

**Méthode** : terme de régularisation ajouté à la perte BPTT qui pousse un ou plusieurs
exposants de Lyapunov vers une **cible fixe** (généralement 0). Estimés et différenciés
pendant l'entraînement par QR décomposition des Jacobiens.
**Cible λ** : **fixe** (pas mobile, pas pilotée par signaux de tâche).
**Phase d'application** : **entraînement seulement**. Pas de contrôle à l'inférence.
**Motivation** : stabilité des gradients, pas changement de régime. Théorie :
`κ₂ ≈ (t−τ) exp(λ_1 − λ_N)` → contrôler λ évite vanishing/exploding gradients sur BPTT.
**Convergence rapportée** : λ₁ d'un LSTM converge vers la cible en < 100 époques.
**Tâches** : séquences longues, copy task, adding task, pMNIST (typique).
**Mémoire lente** : non.

**Recouvrement avec AURA** : λ_max traité comme quantité contrôlée, estimation différentiable,
lien explicite BPTT ↔ exposants.
**Écarts** : contrôle **offline par régularisation** vs AURA **online par contrôleur**,
cible **fixe** vs **mobile fonction de la tâche**, pas de signaux de contrôle issus
de la tâche, pas de mémoire lente. **Ne couvre pas AURA.**

---

## Synthèse différentielle

Ingrédient d'AURA → déjà fait ? par qui ?

| Ingrédient | Fait ? | Par qui | Détail de la différence |
|---|---|---|---|
| RNN BPTT | oui | tous | — |
| Gain adaptatif par signal de tâche | oui | eLife 2024 (incertitude), Noradrenergic 2025 (entropie) | signal différent de « erreur + nouveauté » |
| λ_max mesuré pendant l'entraînement | oui | Gradient Flossing 2023 | **offline, cible fixe** |
| λ_max mesuré **pendant l'inférence** | **non vu** | — | — |
| λ_max comme **variable contrôlée** (pas régularisée) | **non vu** | — | — |
| Cible λ_max **dynamique fonction du signal** | **non vu** | — | — |
| Contrôleur **non différentiable** piloté par erreur + nouveauté | partiellement | eLife (incertitude), Masuda 2022 (baseline) | pas la combinaison erreur + nouveauté |
| Mémoire lente apprise couplée au contrôleur | **non vu dans ces 3 papiers** | — | reservoirs multi-timescale existent (classique) mais pas avec contrôleur |
| Évaluation sur **prévision autonome** sous **distribution shift** | **non vu** | — | continual learning catégoriel oui, forecasting non |

---

## Verdict

**L'intuition générale « IA basée sur le chaos adaptatif » est largement couverte.**
Chaque pilier d'AURA a un précédent. En particulier :
- eLife 2024 est très proche sur l'idée « gain → déstabilisation → meilleure performance
  dans les moments ambigus », avec RNN entraîné, mais sur bistabilité perceptive et
  sans λ_max mesuré.
- Gradient Flossing 2023 est proche sur l'idée « λ comme variable manipulée pendant
  l'entraînement par gradient », mais offline et cible fixe.
- Noradrenergic 2025 est proche sur l'idée « deux timescales de gain pilotées par
  incertitude », mais sur MLP feedforward.

**L'intersection suivante n'apparaît couverte par aucun des trois** :
- RNN entraîné par BPTT **+**
- λ_max **mesuré et piloté en ligne pendant l'inférence** (pas juste régularisé à
  l'entraînement) **+**
- Signal de contrôle = **combinaison erreur de prédiction + nouveauté d'entrée**
  (pas juste incertitude ni juste entropie) **+**
- Cible λ_max **mobile fonction du signal de tâche** (pas fixe à 0) **+**
- **Mémoire lente apprise** couplée au contrôleur **+**
- Évaluation sur **prévision autonome multi-horizon** sous **distribution shift
  temporelle continue** (regime_switch).

## Ce que ça veut dire pour AURA

1. AURA **n'est pas** « une nouvelle architecture IA basée sur la théorie du chaos »
   au sens d'une innovation conceptuelle majeure. Ce terrain est occupé.
2. AURA **peut être** présentée honnêtement comme :
   *« une étude expérimentale comparant quatre signaux de contrôle de gain
   (fixé, nouveauté, erreur de prédiction, hybride) dans un RNN entraîné par BPTT,
   avec mesure explicite de λ_max en ligne, couplé à une mémoire lente apprise,
   sur une tâche de prévision autonome sous changement de distribution. »*
3. **La contribution défendable** est l'intersection non couverte ci-dessus,
   PLUS une comparaison explicite aux trois baselines (Gradient Flossing,
   gain-entropy à la noradrenergic, gain-uncertainty à la Wainstein).
4. Le mot « chaos » doit disparaître des claims si λ_max reste < 0 après Phase 5.
   Il peut revenir si on démontre λ_max ≥ 0 atteignable et utile.

## Décision à prendre avant Phase 5

**Option B.1 — Contribution modeste, défendable.**
Garder AURA comme étude comparative sur l'intersection non couverte. Positionner comme
*ablation study + synthesis* plutôt que *new architecture*. Budget raisonnable.

**Option B.2 — Contribution ambitieuse.**
Reconstruire AURA pour vraiment atteindre λ_max > 0 (Chemin A précédent : retirer le mix
convexe, g_max=4), ET implémenter les 3 baselines (Gradient Flossing, entropy-gain,
uncertainty-gain) pour comparaison directe. Budget : 2× Phase 3+4.

**Option B.3 — Changer d'angle.**
Abandonner l'angle RNN et chercher un terrain moins occupé : contrôle de régime dans
state-space models (Mamba, S4), ou dans un Transformer. Nouvelle Phase 0.

**Ma recommandation** : B.1 d'abord (2–3 h). Si les résultats sur regime_switch tiennent,
on étend en B.2. B.3 n'a de sens que si tu veux vraiment viser une publication avec
nouveauté architecturale.

## Sources consultées

- Noradrenergic-inspired gain modulation (arXiv 2507.14056) — https://arxiv.org/html/2507.14056v2
- Gain neuromodulation mediates perceptual switches (eLife 93191, Wainstein et al. 2025)
  — https://elifesciences.org/reviewed-preprints/93191v1 et PMC12180899
- Gradient Flossing (Engelken NeurIPS 2023)
  — https://proceedings.neurips.cc/paper_files/paper/2023/file/214ce905bf2072535e34b3cf873cbbc8-Paper-Conference.pdf
- Lyapunov spectra of chaotic RNN (Engelken 2020/2023) — arXiv 2006.02427
- Homeostatic regulation of spectral radius (Schubert et al. 2021) — arXiv 2101.10665
- Multi-tasking via baseline control in RNNs (Masuda et al. 2022) — arXiv 2205.06884
- Conceptor-based adaptive control of RNNs (Chaos 2024)
- Adaptation as dynamic regularizer toward edge of chaos (biorxiv 2022.04.29.489963)
- Task-specific programming of chaos (arXiv 2605.19465, 2026)
- Fast efficient coding in gain-adaptive RNN (Nat Comm 2026)
