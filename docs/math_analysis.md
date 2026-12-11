# Analyse mathématique — AURAv2 avec contrôleur entropy

Ce document établit (a) l'équation Jacobienne de la dynamique AURAv2, (b) une approximation champ-moyen de l'exposant de Lyapunov $\lambda_{\max}$, et (c) la raison mathématique pour laquelle le signal de contrôle *volatilité-sortie* (entropy) domine empiriquement les autres.

Les résultats sont informels mais rigoureusement dérivables ; ils constituent la section « theoretical analysis » du papier cible.

## 1. Dynamique AURAv2

### Notations

- $h_t \in \mathbb{R}^n$ : état caché à l'instant $t$
- $m_t \in \mathbb{R}^n$ : trace mémoire lente
- $x_t \in \mathbb{R}$ : entrée (1-D dans ce travail)
- $\hat{y}_t \in \mathbb{R}$ : prédiction
- $W \in \mathbb{R}^{n \times n}$ : poids récurrents, $\rho(W)$ son rayon spectral à l'initialisation
- $U \in \mathbb{R}^{n \times 1}$ : projection entrée
- $V \in \mathbb{R}^{n \times n}$ : projection mémoire lente
- $g_t \in [g_{\min}, g_{\max}]$ : gain scalaire, **détaché de l'autograd**
- $\alpha, \beta$ : taux d'oubli court-terme (par défaut $\alpha=1$ en v0.2) et long-terme
- $\eta$ : taux d'apprentissage du contrôleur

### Équations de la boucle

$$
\begin{aligned}
s_t &= \phi(\hat{y}_{t-1}, \hat{y}_{t-2}, x_t, x_{t-1}) && \text{(signal de contrôle, détaché)} \\
g_t &= \mathrm{clip}\bigl(g_{t-1} + \eta \cdot (s_t - s_{\mathrm{ref}}), [g_{\min}, g_{\max}]\bigr) && \text{(détaché)} \\
\mathrm{pre}_t &= g_t \cdot W h_{t-1} + U x_t + V m_{t-1} && \text{(linéaire)} \\
h_t &= \tanh(\mathrm{pre}_t) && \text{(non-linéaire)} \\
m_t &= (1-\beta) m_{t-1} + \beta h_t && \\
\hat{y}_t &= \mathrm{Readout}([h_t; m_t])
\end{aligned}
$$

Choix du signal $\phi$ définissant le contrôleur :

| Contrôleur | $s_t$ |
|---|---|
| fixed | $0$ (constant) |
| novelty | $\lvert x_t - x_{t-1} \rvert$ |
| error | $\lvert \hat{y}_{t-1} - x_{t-1} \rvert$ |
| hybrid | $\tfrac{1}{2}(\text{novelty} + \text{error})$ |
| **entropy** | $\lvert \hat{y}_{t-1} - \hat{y}_{t-2} \rvert$ |
| uncertainty | $\log \sigma_{t-1}$ (tête probabiliste) |

## 2. Jacobien de la boucle

Puisque $g_t$ est détaché (pas de gradient à travers le contrôleur), le seul chemin différentiable de $h_{t-1}$ à $h_t$ passe par $g_t \cdot W h_{t-1}$. De même $m_{t-1}$ ne dépend de $h_{t-1}$ qu'au pas suivant, donc

$$
\frac{\partial \mathrm{pre}_t}{\partial h_{t-1}} = g_t \cdot W.
$$

L'activation $\tanh$ étant appliquée élément par élément :

$$
\frac{\partial h_t}{\partial \mathrm{pre}_t} = \mathrm{diag}(1 - \tanh^2(\mathrm{pre}_t)) = \mathrm{diag}(\mathbf{1} - h_t \odot h_t) =: D_t.
$$

Les entrées de $D_t$ sont dans $[0,1]$. Elles tendent vers $0$ quand le neurone sature ($\lvert h_{t,i} \rvert \to 1$) et vers $1$ quand il est actif près de zéro.

$$
\boxed{ J_t \; := \; \frac{\partial h_t}{\partial h_{t-1}} \; = \; D_t \cdot g_t \cdot W. }
$$

**Observation clé.** Le Jacobien est le produit d'une matrice de saturation $D_t$ (dépendante de l'état courant), d'un scalaire modulable $g_t$, et d'une matrice fixe $W$. Le contrôleur agit uniquement sur $g_t$ ; la saturation est une conséquence de la dynamique.

## 3. Exposant de Lyapunov — approximation champ-moyen

L'exposant de Lyapunov maximal est défini par

$$
\lambda_{\max} = \lim_{T \to \infty} \frac{1}{T} \log \Bigl\lVert \prod_{t=1}^{T} J_t \cdot v_0 \Bigr\rVert
$$

pour $v_0$ une direction générique. Sous l'hypothèse (approximative) que les $J_t$ ont des directions dominantes peu corrélées et qu'ils agissent de manière asymptotiquement multiplicative sur la norme de $v$, on peut écrire

$$
\lambda_{\max} \; \approx \; \mathbb{E}_t \bigl[\log \lVert J_t \rVert_{\mathrm{op}}\bigr].
$$

Par propriétés élémentaires des normes et parce que $D_t$ est diagonale positive et $g_t > 0$ :

$$
\lVert J_t \rVert_{\mathrm{op}} \; \leq \; \lVert D_t \rVert_{\mathrm{op}} \cdot g_t \cdot \lVert W \rVert_{\mathrm{op}} \; = \; \max_i (1 - h_{t,i}^2) \cdot g_t \cdot \sigma_{\max}(W),
$$

avec $\sigma_{\max}(W) = \rho(W)$ pour $W$ orthogonal (notre initialisation), et donc

$$
\boxed{ \lambda_{\max} \; \approx \; \log\rho(W) \;+\; \mathbb{E}_t[\log g_t] \;+\; \mathbb{E}_t\bigl[\log \max_i (1 - h_{t,i}^2)\bigr]. }
$$

Cette décomposition isole trois contributions :

| Terme | Signification | Levier |
|---|---|---|
| $\log \rho(W)$ | rayon spectral structurel | **initialisation** ($\rho \in \{0.9, 1.1, 1.3, 1.5\}$ sweep Phase 7) |
| $\mathbb{E}[\log g_t]$ | gain moyen dynamique | **contrôleur** |
| $\mathbb{E}[\log \max_i (1 - h_{t,i}^2)]$ | activité (anti-saturation) | **émerge de la dynamique** |

**Condition pour $\lambda_{\max} > 0$** :

$$
\mathbb{E}[\log g_t] \;+\; \mathbb{E}\bigl[\log \max_i(1-h^2_{t,i})\bigr] \;>\; -\log \rho(W).
$$

Avec $\rho(W)=0.9$ (Phase 8a sweet spot) : $-\log 0.9 \approx 0.105$. Avec $\rho=1.1$ : $-\log 1.1 \approx -0.095$ (négatif, donc même un petit terme positif côté droit suffit). Avec $\rho=1.5$ : $-\log 1.5 \approx -0.405$.

**Cette équation explique le pattern Phase 7** : plus $\rho$ est grand, plus la barrière est basse, plus $\lambda_{\max}>0$ est atteignable. Et plus les activations $h_{t,i}$ sont loin de la saturation, plus le terme $\mathbb{E}[\log(1-h^2)]$ est près de $0$ (donc favorable).

## 4. Lien volatilité-sortie ↔ saturation ↔ $\lambda_{\max}$

C'est la pierre angulaire du choix du signal entropy. Montrons que la volatilité de sortie, utilisée comme signal de contrôle, implémente un **feedback positif** vers un régime à faible saturation — donc vers un $\lambda_{\max}$ plus élevé.

### 4.1 Volatilité-sortie ↔ activité interne

La volatilité de sortie est $v_t := \lvert \hat{y}_t - \hat{y}_{t-1} \rvert$. Si la lecture $\mathrm{Readout}$ est Lipschitz de constante $L_R$ sur la plage d'intérêt,

$$
v_t \; \leq \; L_R \cdot \lVert [h_t; m_t] - [h_{t-1}; m_{t-1}] \rVert \; \leq \; L_R \cdot (\lVert h_t - h_{t-1}\rVert + \beta \lVert h_{t-1} - m_{t-2}\rVert).
$$

Au premier ordre en $\beta$ petit, $v_t \approx L_R \lVert h_t - h_{t-1} \rVert$. Donc **volatilité-sortie élevée ⇔ pas d'état interne grand**.

### 4.2 Pas d'état interne et saturation

On a

$$
h_t - h_{t-1} \; = \; \tanh(\mathrm{pre}_t) - h_{t-1}.
$$

Décomposons $h_{t-1} = \tanh(\mathrm{pre}_{t-1})$. Pour deux entrées proches de $\mathrm{pre}$, par Taylor,

$$
\lVert h_t - h_{t-1} \rVert \; \approx \; \lVert D_{t-1} \cdot (\mathrm{pre}_t - \mathrm{pre}_{t-1}) \rVert.
$$

Si les neurones sont saturés, $D_{t-1} \to 0$ et $\lVert h_t - h_{t-1}\rVert \to 0$ : **saturation ⇒ faible volatilité**. Inversement, $D_{t-1}$ grand ⇔ neurones actifs ⇔ volatilité amplifiée.

Donc :

$$
\boxed{ v_t \; \text{grand} \; \Longleftrightarrow \; \mathbb{E}[\log(1 - h^2_{t,i})] \; \text{proche de 0} \; \Longleftrightarrow \; \lambda_{\max} \; \text{non négligeable}. }
$$

### 4.3 Contrôleur entropy comme feedback positif

Le contrôleur entropy applique

$$
g_t \; = \; \mathrm{clip}\bigl(g_{t-1} + \eta (v_{t-1} - v_{\mathrm{ref}}), [g_{\min}, g_{\max}]\bigr).
$$

Quand $v_{t-1} > v_{\mathrm{ref}}$ (volatilité élevée, i.e. régime actif), $g_t$ augmente. Quand $g_t$ augmente, le terme $\mathbb{E}[\log g_t]$ dans la décomposition champ-moyen de $\lambda_{\max}$ croît. L'augmentation de $\lambda_{\max}$ **amplifie** encore les perturbations et maintient les activations loin de la saturation, ce qui **maintient $v_t$ élevé**. C'est une boucle de rétroaction positive **stabilisée** par le clip supérieur $g_{\max}$.

À l'inverse, quand le signal est localement calme ($v_{t-1} < v_{\mathrm{ref}}$), $g_t$ diminue, le système revient vers un régime plus contractif, fonction de stockage/mémoire (idéal pour moyennage et filtrage).

Cette alternance régime expansif ↔ régime contractif, pilotée par la **sortie du réseau lui-même**, est la raison pour laquelle entropy est le seul signal observé qui maintienne $\lambda_{\max} > 0$ en moyenne (Phase 8b Mackey-Glass). Les signaux novelty et error dépendent de $x_t$ exogène et ne sont **pas** corrélés à la saturation interne — c'est pourquoi ils échouent à implémenter ce feedback.

## 5. Comparaison aux autres signaux

| Signal | Corrélé à $D_t$ interne ? | Maintient $\lambda_{\max}>0$ ? |
|---|---|---|
| fixed | non (constant) | non (BPTT contracte $W$) |
| novelty $\lvert \Delta x \rvert$ | non (exogène) | non |
| error $\lvert \hat{y} - x \rvert$ | partiellement (bruit sortie) | non |
| hybrid | mixte | non |
| **entropy** $\lvert \Delta \hat{y} \rvert$ | **oui (par §4.1)** | **oui empiriquement** |
| uncertainty $\log\sigma$ | indirectement | non — NLL pousse $\log\sigma$ dans le mauvais sens |

## 6. Limites de l'analyse

- Champ-moyen suppose des directions de $J_t$ faiblement corrélées en temps. C'est une approximation ; les écarts expliquent pourquoi les $\lambda_{\max}$ mesurés par Benettin diffèrent de la borne par la norme.
- $L_R$ dépend de la zone d'opération du Readout, qui est elle-même entraînée.
- La boucle de rétroaction §4.3 utilise un délai d'un pas ($v_{t-1} \to g_t$). Une analyse fréquentielle fine devrait garantir stabilité — en pratique le clip $g \in [g_{\min}, g_{\max}]$ et le facteur $\eta = 0.02$ assurent la stabilité à vue.
- Ces résultats sont **locaux** (autour d'une trajectoire). Les affirmations globales demanderaient un outil de systèmes dynamiques plus poussé.

## 7. Résumé pour le papier

**Proposition 1 (Jacobien).** Pour AURAv2 avec gain détaché, $J_t = D_t \cdot g_t \cdot W$ où $D_t = \mathrm{diag}(\mathbf{1} - h_t^{\odot 2})$.

**Proposition 2 (Lyapunov champ-moyen).** $\lambda_{\max} \approx \log\rho(W) + \mathbb{E}[\log g_t] + \mathbb{E}[\log\max_i(1-h_{t,i}^2)]$.

**Proposition 3 (feedback entropy).** Le signal de volatilité-sortie $v_t = \lvert\Delta \hat{y}_t\rvert$ est positivement corrélé à la non-saturation des neurones $\mathrm{diag}(D_t)$ via la Lipschitz-continuité du Readout. Par conséquent, le contrôleur entropy implémente un feedback positif maintenant les activations dans le régime actif, ce qui préserve $\lambda_{\max}$ non négligeable à travers BPTT.

Ces trois propositions constituent la justification mathématique minimale du choix de signal, à insérer en section 3 du papier.
