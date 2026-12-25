"""Re-analyze Phase 26 with alternative basin definitions."""
import csv, math, pathlib, numpy as np

rows = list(csv.DictReader(open(r"c:\Users\lenovo\aura\results\phase26\phase26_per_seed.csv")))
for r in rows:
    r["seed"] = int(r["seed"])
    for k in ("auto_rmse_h100","lambda_max","loss_20","grad_norm_20","saturation_20",
              "loss_50","grad_norm_50","saturation_50",
              "loss_100","grad_norm_100","saturation_100"):
        try:
            r[k] = float(r[k])
        except (KeyError, ValueError):
            r[k] = float("nan")

h100s = sorted([r["auto_rmse_h100"] for r in rows])
print("Full sorted h100 distribution:")
for i, v in enumerate(h100s):
    print(f"  rank {i+1:>2}: {v:.3f}")

def auroc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    pos = s[y==1]; neg = s[y==0]
    if len(pos)==0 or len(neg)==0: return float("nan")
    n = 0; wins = 0.0
    for p in pos:
        for q in neg:
            n += 1
            if p > q: wins += 1
            elif p == q: wins += 0.5
    return wins / n

print("\n=== AUROCs for different basin thresholds ===")
FEATS = ["loss_20","grad_norm_20","saturation_20",
         "loss_50","grad_norm_50","saturation_50",
         "loss_100","grad_norm_100","saturation_100",
         "lambda_max"]
for thresh in (0.85, 1.0, 1.2, 1.5, 1.8):
    labs = [1 if r["auto_rmse_h100"] <= thresh else 0 for r in rows]
    n_good = sum(labs)
    print(f"\nthreshold h100<={thresh} => good {n_good}/{len(rows)}")
    for f in FEATS:
        vals = [r[f] for r in rows]
        if all(math.isnan(v) for v in vals): continue
        a_hi = auroc(vals, labs)                # high f => good
        a_lo = auroc([-v for v in vals], labs)  # low f => good
        best_a = max(a_hi, a_lo)
        direction = ">" if a_hi >= a_lo else "<"
        print(f"  {f:>16s} | AUROC(high=good)={a_hi:.3f} | AUROC(low=good)={a_lo:.3f} | best={best_a:.3f} ({direction})")

# Also: is it a GAP (bimodal) or a continuum?
print("\n=== Gaps between consecutive h100 ranks ===")
gaps = [(h100s[i+1] - h100s[i], h100s[i], h100s[i+1]) for i in range(len(h100s)-1)]
gaps.sort(reverse=True)
print("top-5 gaps:")
for g, a, b in gaps[:5]:
    print(f"  gap={g:.3f} between {a:.3f} and {b:.3f}")
