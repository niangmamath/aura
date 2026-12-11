"""Reproduit le resultat principal de AURA en lisant les CSV deja produits.

N'entraine RIEN : charge results/phase12/phase12_raw.csv et
results/phase15bis/phase15bis_raw.csv, calcule les tests Welch, imprime
le tableau. Permet a un reviewer de verifier les p-values rapportees
dans l'article sans retraining.

Usage : python scripts/reproduce_main_result.py
"""
from __future__ import annotations
import pathlib, sys
from math import sqrt, erf
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    md = a.mean() - b.mean()
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = md / se
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = md / sp
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return md, t, d, p


def check(path):
    if not path.exists():
        print(f"MISSING : {path} -- run reproduce_all.py first", file=sys.stderr)
        sys.exit(1)


def main():
    p12 = RES / "phase12" / "phase12_raw.csv"
    p15b = RES / "phase15bis" / "phase15bis_raw.csv"
    for p in (p12, p15b):
        check(p)

    print("=== Phase 12 : entropy vs fixed, regime_switch, W trainable, n=20 ===")
    df = pd.read_csv(p12)
    af = df[df.controller == "fixed"]["auto_rmse_h100"].values
    ae = df[df.controller == "entropy"]["auto_rmse_h100"].values
    md, t, d, p = welch(af, ae)
    print(f"  fixed   : mean={af.mean():.3f}+/-{af.std(ddof=1):.3f}  (n={len(af)})")
    print(f"  entropy : mean={ae.mean():.3f}+/-{ae.std(ddof=1):.3f}  (n={len(ae)})")
    print(f"  Welch (unilateral) : Delta={md:+.3f} | t={t:+.2f} | d={d:+.2f} | p={p:.4f}")
    print(f"  Expected : d~0.62, p~0.024 (article)\n")

    print("=== Phase 15bis : causal ablation, 3 arms, n=20 ===")
    df = pd.read_csv(p15b)
    for (a, b) in [("fixed","entropy"), ("fixed","random"), ("random","entropy")]:
        xa = df[df.controller == a]["auto_rmse_h100"].values
        xb = df[df.controller == b]["auto_rmse_h100"].values
        md, t, d, p = welch(xa, xb)
        print(f"  {a:>7s} - {b:<7s} : Delta={md:+.3f} | t={t:+.2f} | d={d:+.2f} | p={p:.4f}")
    print("  Expected for random-entropy : d~1.05, p~0.0005 (article)\n")


if __name__ == "__main__":
    main()
