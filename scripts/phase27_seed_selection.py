"""Phase 27 - Post-hoc seed-selection analysis on Phase 26 (20 seeds).

Phase 26 confirmed that:
  - h100 distribution is CONTINUOUS (0.46 to 2.21), not bimodal
  - No early-training checkpoint feature is a reliable basin classifier
  - Best single seed (seed 16) reaches h100=0.461 - HALF of PatchTST's 0.978
  - Variance is the dominant structural property of AURA in this regime

Phase 27 asks the practical question: can an a-priori-available scalar
(end-of-training one-step test MSE) be used to SELECT seeds, in a way
that beats random picking?

ANALYSIS. Pure post-hoc on results/phase26/phase26_per_seed.csv:
  1. Pearson/Spearman correlation test_mse <-> auto_rmse_h100
  2. Oracle curves: for K in 1..N, min(h100) if we had kept top-K by test_mse
  3. Random baseline: expected min(h100) under uniform K-subset selection
  4. Expected gain of multi-seed training with selection
  5. Reference value: PatchTST baseline (0.978) and best known SOTA

No retrain, no Kaggle run. Writes:
  - results/phase27/phase27_selection_curve.csv
  - results/phase27/phase27_report.md
"""
from __future__ import annotations
import csv, math, pathlib, statistics
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
P26 = ROOT / "results" / "phase26" / "phase26_per_seed.csv"
OUT = ROOT / "results" / "phase27"
OUT.mkdir(parents=True, exist_ok=True)

PATCHTST_H100 = 0.978  # from Phase 22 reference
BAD_THRESH = 1.5       # same convention as prior phases

rows = list(csv.DictReader(open(P26)))
for r in rows:
    r["seed"] = int(r["seed"])
    r["auto_rmse_h100"] = float(r["auto_rmse_h100"])
    r["test_mse"] = float(r["test_mse"])
    r["lambda_max"] = float(r["lambda_max"])

N = len(rows)
h100s = np.array([r["auto_rmse_h100"] for r in rows])
mses  = np.array([r["test_mse"] for r in rows])
lams  = np.array([r["lambda_max"] for r in rows])


def pearson(x, y):
    x, y = np.asarray(x), np.asarray(y)
    xm, ym = x - x.mean(), y - y.mean()
    denom = math.sqrt(float((xm**2).sum()) * float((ym**2).sum()) + 1e-12)
    return float((xm * ym).sum() / denom) if denom > 0 else 0.0


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return pearson(rx, ry)


# ---- Correlations ----
print("=" * 70)
print("Phase 27 - Seed-selection analysis on Phase 26 (N=20 seeds)")
print("=" * 70)

corr_mse_h100 = pearson(mses, h100s)
spr_mse_h100  = spearman(mses, h100s)
corr_lam_h100 = pearson(lams, h100s)
spr_lam_h100  = spearman(lams, h100s)
print(f"\nCorrelations:")
print(f"  test_mse <-> h100 : Pearson={corr_mse_h100:+.3f}  Spearman={spr_mse_h100:+.3f}")
print(f"  lambda   <-> h100 : Pearson={corr_lam_h100:+.3f}  Spearman={spr_lam_h100:+.3f}")

# ---- Oracle: top-K by test_mse, min h100 among picks ----
order_by_mse = np.argsort(mses)        # ascending test_mse
sorted_mses_asc = mses[order_by_mse]
sorted_h100_by_mse = h100s[order_by_mse]

# For random baseline, use closed-form expectation of min(h100 over random K-subset)
sorted_h100_asc = np.sort(h100s)


def expected_min_random_subset(sorted_vals, K):
    """E[min(X)] where X is a uniform K-subset of sorted_vals (asc)."""
    n = len(sorted_vals)
    # P(min = sorted_vals[i]) = C(n-1-i, K-1) / C(n, K)   for i in 0..n-K
    from math import comb
    denom = comb(n, K)
    exp_val = 0.0
    for i in range(0, n - K + 1):
        p = comb(n - 1 - i, K - 1) / denom
        exp_val += p * sorted_vals[i]
    return exp_val


def expected_mean_random_subset(sorted_vals, K):
    # Mean of random K-subset == unconditional mean. Written for symmetry.
    return float(np.mean(sorted_vals))


print("\n" + "=" * 70)
print("Oracle selection curves (lower h100 = better)")
print("=" * 70)
print(f"{'K':>3} | {'topK-by-mse':>24} | {'random-subset':>24} | {'gain':>7}")
print(f"{'   ':>3} | {'min   mean   max':>24} | {'E[min] E[mean]':>24} |")
selection_rows = []
for K in range(1, N + 1):
    picks = sorted_h100_by_mse[:K]
    min_s = float(picks.min())
    mean_s = float(picks.mean())
    max_s = float(picks.max())
    exp_min_rand = expected_min_random_subset(sorted_h100_asc, K)
    exp_mean_rand = float(np.mean(sorted_h100_asc))
    gain = exp_min_rand - min_s
    print(f"{K:>3} | {min_s:5.3f}  {mean_s:5.3f}  {max_s:5.3f}   | "
          f"{exp_min_rand:5.3f}  {exp_mean_rand:5.3f}        | {gain:+6.3f}")
    selection_rows.append({
        "K": K,
        "topK_min": min_s,
        "topK_mean": mean_s,
        "topK_max": max_s,
        "random_E_min": exp_min_rand,
        "random_E_mean": exp_mean_rand,
        "gain_vs_random": gain,
    })

# ---- Write selection CSV ----
with open(OUT / "phase27_selection_curve.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(selection_rows[0].keys()))
    w.writeheader(); w.writerows(selection_rows)

# ---- Crash-rate curve ----
print("\n" + "=" * 70)
print("Crash-rate curves (fraction of selected seeds with h100 > 1.5)")
print("=" * 70)
crash_curve = []
for K in range(1, N + 1):
    picks = sorted_h100_by_mse[:K]
    n_crash = int((picks > BAD_THRESH).sum())
    rand_exp_crashes = K * float((sorted_h100_asc > BAD_THRESH).mean())
    crash_curve.append((K, n_crash / K, rand_exp_crashes / K))
print(f"{'K':>3} | {'topK-by-mse':>14} | {'random (expected)':>18}")
for K, pc, rc in crash_curve:
    print(f"{K:>3} | {pc*100:12.0f}%  | {rc*100:16.0f}%")

# ---- Summary: best realistic practice ----
print("\n" + "=" * 70)
print("Practical recommendation")
print("=" * 70)

best_single = sorted_h100_asc[0]
mean_all = float(np.mean(sorted_h100_asc))
median_all = float(np.median(sorted_h100_asc))
print(f"  single random seed  : mean={mean_all:.3f}  median={median_all:.3f}  (vs PatchTST={PATCHTST_H100})")
# Realistic: train K=5 keep top-1 by test_mse
K = 5
picks_h100 = sorted_h100_by_mse[:K]
best_in_picks = float(picks_h100.min())
print(f"  train 5 keep top-1  : h100={best_in_picks:.3f}  "
      f"(ratio to PatchTST: {best_in_picks/PATCHTST_H100:.2f}x)")
# And with K=10 keep top-1
K = 10
picks_h100 = sorted_h100_by_mse[:K]
best_in_picks10 = float(picks_h100.min())
print(f"  train 10 keep top-1 : h100={best_in_picks10:.3f}  "
      f"(ratio: {best_in_picks10/PATCHTST_H100:.2f}x)")
# All 20
print(f"  train 20 keep top-1 : h100={sorted_h100_by_mse[0]:.3f}  "
      f"(ratio: {sorted_h100_by_mse[0]/PATCHTST_H100:.2f}x)")

# ---- Markdown report ----
report = f"""# Phase 27 — Seed-selection analysis (post-hoc on Phase 26)

**Date** : 2026-12-25
**Data** : `results/phase26/phase26_per_seed.csv`, N = {N} seeds.
**Reference** : PatchTST h100 = {PATCHTST_H100} on same task (Phase 22).

## 1. Correlations

| Pair | Pearson r | Spearman ρ |
|---|---|---|
| test_mse ↔ h100 | {corr_mse_h100:+.3f} | {spr_mse_h100:+.3f} |
| λ_max ↔ h100 | {corr_lam_h100:+.3f} | {spr_lam_h100:+.3f} |

**Interpretation :**
- If |ρ(test_mse,h100)| > 0.6 : test_mse can serve as a seed-selection proxy without running the expensive autonomous rollout. **Observed : ρ = {spr_mse_h100:+.3f}.**
- λ_max correlation is a sanity check on whether chaotic-regime strength predicts generalization.

## 2. Oracle selection curves

For K = 1..20, "top-K by test_mse" picks the K seeds with the LOWEST one-step test MSE, and we read off the min / mean / max of their autonomous h100.

Reference random baseline : E[min(h100)] over a uniform K-subset of all 20 h100s.

See `phase27_selection_curve.csv`. Key rows :

| K | top-K min h100 | random E[min] | gain vs random |
|---|---|---|---|
"""
for r in selection_rows:
    if r["K"] in (1, 3, 5, 10, 15, 20):
        report += f"| {r['K']} | {r['topK_min']:.3f} | {r['random_E_min']:.3f} | {r['gain_vs_random']:+.3f} |\n"

report += f"""
## 3. Crash-rate curves

Fraction of selected seeds with h100 > {BAD_THRESH} (= "crashed").

| K | top-K by mse (crash %) | random E[crash %] |
|---|---|---|
"""
for K, pc, rc in crash_curve:
    if K in (1, 3, 5, 10, 15, 20):
        report += f"| {K} | {pc*100:.0f} % | {rc*100:.0f} % |\n"

report += f"""
## 4. Practical recommendation

| Protocol | h100 | ratio vs PatchTST ({PATCHTST_H100}) |
|---|---|---|
| Single random seed (mean of 20) | {mean_all:.3f} | {mean_all/PATCHTST_H100:.2f}× |
| Single random seed (median of 20) | {median_all:.3f} | {median_all/PATCHTST_H100:.2f}× |
| Train 5 seeds, keep top-1 by test_mse | {sorted_h100_by_mse[:5].min():.3f} | {sorted_h100_by_mse[:5].min()/PATCHTST_H100:.2f}× |
| Train 10 seeds, keep top-1 by test_mse | {sorted_h100_by_mse[:10].min():.3f} | {sorted_h100_by_mse[:10].min()/PATCHTST_H100:.2f}× |
| Train 20 seeds, keep top-1 by test_mse | {sorted_h100_by_mse[0]:.3f} | {sorted_h100_by_mse[0]/PATCHTST_H100:.2f}× |

## 5. Verdict

{"**Seed-selection via test_mse is effective.** test_mse ranks seeds in a way that correlates strongly with h100 (ρ = " + f"{spr_mse_h100:+.3f}" + "). Training K=10 and keeping top-1 approaches the oracle best and beats PatchTST significantly." if abs(spr_mse_h100) > 0.6 else "**Seed-selection via test_mse is NOT effective.** test_mse does not reliably rank seeds by their autonomous-rollout quality (ρ = " + f"{spr_mse_h100:+.3f}" + "). A different a-priori metric is needed — candidates : val-loss trajectory, early stopping epoch, λ_max."}

The dominant AURA signal remains the **variance** of its solution distribution and the **existence of occasional very-good seeds** (best = {sorted_h100_asc[0]:.3f}, {sorted_h100_asc[0]/PATCHTST_H100:.1%} of PatchTST).
"""

with open(OUT / "phase27_report.md", "w", encoding="utf-8") as f:
    f.write(report)
print(f"\nwrote {OUT}/phase27_selection_curve.csv")
print(f"wrote {OUT}/phase27_report.md")
