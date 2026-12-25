# Phase 27 — Seed-selection analysis (post-hoc on Phase 26)

**Date** : 2026-12-25
**Data** : `results/phase26/phase26_per_seed.csv`, N = 20 seeds.
**Reference** : PatchTST h100 = 0.978 on same task (Phase 22).

## 1. Correlations

| Pair | Pearson r | Spearman ρ |
|---|---|---|
| test_mse ↔ h100 | -0.205 | -0.317 |
| λ_max ↔ h100 | +0.040 | +0.056 |

**Interpretation :**
- If |ρ(test_mse,h100)| > 0.6 : test_mse can serve as a seed-selection proxy without running the expensive autonomous rollout. **Observed : ρ = -0.317.**
- λ_max correlation is a sanity check on whether chaotic-regime strength predicts generalization.

## 2. Oracle selection curves

For K = 1..20, "top-K by test_mse" picks the K seeds with the LOWEST one-step test MSE, and we read off the min / mean / max of their autonomous h100.

Reference random baseline : E[min(h100)] over a uniform K-subset of all 20 h100s.

See `phase27_selection_curve.csv`. Key rows :

| K | top-K min h100 | random E[min] | gain vs random |
|---|---|---|---|
| 1 | 0.782 | 1.387 | +0.604 |
| 3 | 0.782 | 0.877 | +0.094 |
| 5 | 0.782 | 0.721 | -0.062 |
| 10 | 0.735 | 0.586 | -0.149 |
| 15 | 0.461 | 0.516 | +0.055 |
| 20 | 0.461 | 0.461 | +0.000 |

## 3. Crash-rate curves

Fraction of selected seeds with h100 > 1.5 (= "crashed").

| K | top-K by mse (crash %) | random E[crash %] |
|---|---|---|
| 1 | 0 % | 45 % |
| 3 | 67 % | 45 % |
| 5 | 60 % | 45 % |
| 10 | 70 % | 45 % |
| 15 | 53 % | 45 % |
| 20 | 45 % | 45 % |

## 4. Practical recommendation

| Protocol | h100 | ratio vs PatchTST (0.978) |
|---|---|---|
| Single random seed (mean of 20) | 1.387 | 1.42× |
| Single random seed (median of 20) | 1.358 | 1.39× |
| Train 5 seeds, keep top-1 by test_mse | 0.782 | 0.80× |
| Train 10 seeds, keep top-1 by test_mse | 0.735 | 0.75× |
| Train 20 seeds, keep top-1 by test_mse | 0.782 | 0.80× |

## 5. Verdict

**Seed-selection via test_mse is NOT effective.** test_mse does not reliably rank seeds by their autonomous-rollout quality (ρ = -0.317). A different a-priori metric is needed — candidates : val-loss trajectory, early stopping epoch, λ_max.

The dominant AURA signal remains the **variance** of its solution distribution and the **existence of occasional very-good seeds** (best = 0.461, 47.1% of PatchTST).
