"""Deep separability analysis of Phase 25 batch log.

For each (feature, window) combination, compute:
- Cohen's d between good (seeds 3,5) and bad (seeds 1,2,4)
- Welch's t stat + p-value
- Area under ROC (if one trained a simple threshold classifier from single-seed averages)

Also: scan for a BIFURCATION POINT — the batch index at which the two basins
first become statistically separable (|d| > 1.0 sustained).
"""
import pathlib, csv, math
import numpy as np

ROOT = pathlib.Path(r"c:\Users\lenovo\aura\results\phase25")
rows = list(csv.DictReader(open(ROOT / "phase25_batch_log.csv")))
for r in rows:
    for k in ("seed","epoch","batch"): r[k] = int(r[k])
    for k in ("loss","h_norm","saturation","gain_mean","sigma_W","eff_gain","grad_norm"): r[k] = float(r[k])

GOOD = {3, 5}; BAD = {1, 2, 4}
FEATURES = ["loss","h_norm","saturation","sigma_W","eff_gain","grad_norm"]

# ---- reindex: for each seed, batches are local 1..N
by_seed = {s: sorted([r for r in rows if r["seed"] == s], key=lambda r: r["batch"]) for s in (1,2,3,4,5)}
n_batches = min(len(v) for v in by_seed.values())
print(f"instrumented batches/seed: {n_batches}")
print(f"seeds: good={sorted(GOOD)} bad={sorted(BAD)}\n")

def cohen_d(x, y):
    x, y = np.asarray(x), np.asarray(y)
    nx, ny = len(x), len(y)
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp = math.sqrt(((nx-1)*sx**2 + (ny-1)*sy**2) / (nx+ny-2) + 1e-12)
    return (x.mean() - y.mean()) / sp if sp > 0 else 0.0

def welch_t(x, y):
    x, y = np.asarray(x), np.asarray(y)
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = math.sqrt(vx/nx + vy/ny + 1e-12)
    t = (mx - my) / se if se > 0 else 0.0
    # df (Welch-Satterthwaite)
    num = (vx/nx + vy/ny)**2
    den = (vx/nx)**2/(nx-1) + (vy/ny)**2/(ny-1) + 1e-12
    df = num/den
    return t, df

# ---- feature-level per-seed scalar via WINDOW mean, then d across seeds
def window_scalar(seed, feature, k_start, k_end):
    return np.mean([by_seed[seed][i][feature] for i in range(k_start, min(k_end, n_batches))])

WINDOWS = [(0,20), (0,50), (0,100), (0,200), (0,500), (0,n_batches),
           (50,100), (100,200), (200,500), (500,n_batches)]

print("=" * 96)
print(f"{'window':>14} | {'feature':>11} | {'good(mean±sd)':>20} | {'bad(mean±sd)':>20} | {'d':>6} | {'t':>6}")
print("-" * 96)
for (a,b) in WINDOWS:
    for feat in FEATURES:
        g = [window_scalar(s, feat, a, b) for s in GOOD]
        d = [window_scalar(s, feat, a, b) for s in BAD]
        cd = cohen_d(g, d)
        t, _ = welch_t(g, d)
        print(f"  [{a:>4},{b:>4}] | {feat:>11} | {np.mean(g):+.4f} ± {np.std(g):.4f} | "
              f"{np.mean(d):+.4f} ± {np.std(d):.4f} | {cd:+6.2f} | {t:+6.2f}")
    print()

# ---- SLIDING-WINDOW BIFURCATION SCAN
# For each feature, slide a width-50 window across batches; find the earliest
# window where |d| stays above 1.0 for 3 consecutive windows.
print("=" * 70)
print("BIFURCATION SCAN (window=50, threshold |d|>=1.0 for 3 consecutive)")
print("=" * 70)
WIN = 50
STRIDE = 10
for feat in FEATURES:
    ds = []
    centers = []
    for start in range(0, n_batches - WIN, STRIDE):
        g = [window_scalar(s, feat, start, start+WIN) for s in GOOD]
        d = [window_scalar(s, feat, start, start+WIN) for s in BAD]
        ds.append(cohen_d(g, d))
        centers.append(start + WIN // 2)
    ds = np.array(ds)
    # find first index with |d|>=1.0 and |d| at next 2 windows also >=1.0
    bif_batch = None
    for i in range(len(ds) - 2):
        if abs(ds[i]) >= 1.0 and abs(ds[i+1]) >= 1.0 and abs(ds[i+2]) >= 1.0:
            bif_batch = centers[i]; break
    max_abs_d = float(np.max(np.abs(ds)))
    max_at = centers[int(np.argmax(np.abs(ds)))]
    print(f"  {feat:>11} | max|d|={max_abs_d:5.2f} @ batch {max_at:>4} | "
          f"bifurcation @ batch {bif_batch if bif_batch is not None else 'never'}")

# ---- PER-SEED TRAJECTORY SIGNATURE (late window stable mean)
print("\n" + "=" * 70)
print("PER-SEED LATE-WINDOW MEANS (batches 500-end) — raw table")
print("=" * 70)
print(f"{'seed':>4} | {'basin':>5} | " + " | ".join(f"{f:>10}" for f in FEATURES))
for s in (1,2,3,4,5):
    basin = "GOOD" if s in GOOD else "BAD"
    vals = [window_scalar(s, f, 500, n_batches) for f in FEATURES]
    print(f"{s:>4} | {basin:>5} | " + " | ".join(f"{v:+10.4f}" for v in vals))

# ---- EVOLUTION of h_norm per seed (sample every 100 batches)
print("\n" + "=" * 70)
print("H_NORM evolution per seed (mean over 50-batch bins)")
print("=" * 70)
print(f"{'seed':>4} | {'basin':>5} | " + " | ".join(f"b{i*50:>4}" for i in range(0, n_batches // 50)))
for s in (1,2,3,4,5):
    basin = "G" if s in GOOD else "B"
    bins = [np.mean([by_seed[s][j]["h_norm"] for j in range(i*50, min((i+1)*50, n_batches))])
            for i in range(n_batches // 50)]
    print(f"{s:>4} | {basin:>5} | " + " | ".join(f"{b:>5.2f}" for b in bins))

print("\n" + "=" * 70)
print("LOSS evolution per seed (mean over 50-batch bins)")
print("=" * 70)
for s in (1,2,3,4,5):
    basin = "G" if s in GOOD else "B"
    bins = [np.mean([by_seed[s][j]["loss"] for j in range(i*50, min((i+1)*50, n_batches))])
            for i in range(n_batches // 50)]
    print(f"{s:>4} | {basin:>5} | " + " | ".join(f"{b:>5.3f}" for b in bins))
