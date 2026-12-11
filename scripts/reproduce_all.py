"""Enchaine toutes les phases cles de AURA pour reproduction complete.

Ordre :
  Phase 10a  (W gele, n=20)                    ~1h30
  Phase 11   (W entrainable, sweep rho)        ~2h
  Phase 12   (confirmation n=20, rho=1.3)      ~1h55
  Phase 15bis(ablation causale random)         ~3h
  Phase 16   (generalisation synthetique)      ~5h
  make_main_figure.py + make_article_docx.py

Total approximatif : 12-14h sur CPU.

Les phases 13, 14, 15, 17 ne sont pas enchainees ici : elles explorent les limites
(donnees reelles, tuning, drift) et ne sont pas requises pour reproduire le resultat
principal. Les lancer individuellement si besoin : python scripts/phaseXX_*.py

Usage :
  python scripts/download_data.py        # optionnel, requis seulement pour phase13/14/15
  python scripts/reproduce_all.py        # enchaine tout
"""
from __future__ import annotations
import subprocess, sys, pathlib, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

PHASES = [
    ("phase10a_n20_sweetspot.py",       "Phase 10a (W frozen, n=20, main result)"),
    ("phase11_wtrain.py",               "Phase 11 (W trainable, sweep rho)"),
    ("phase12_wtrain_n20.py",           "Phase 12 (confirmation n=20)"),
    ("phase15bis_random_ablation.py",   "Phase 15bis (causal ablation)"),
    ("phase16_generalization.py",       "Phase 16 (synthetic generalization)"),
]

POST = [
    ("make_main_figure.py",     "regenerate docs/figures/main_result"),
    ("make_article_docx.py",    "regenerate docs/AURA_*.docx"),
]


def run(script, label):
    t0 = time.time()
    print(f"\n=== {label} ===", flush=True)
    r = subprocess.run([sys.executable, "-u", str(SCRIPTS / script)])
    dt = time.time() - t0
    status = "OK" if r.returncode == 0 else f"FAILED ({r.returncode})"
    print(f"=== {label} : {status} in {dt:.0f}s ===", flush=True)
    return r.returncode == 0


def main():
    t0 = time.time()
    for s, l in PHASES + POST:
        if not run(s, l):
            print(f"\nAborting : {l} failed.")
            sys.exit(1)
    print(f"\nAll done in {(time.time()-t0)/3600:.1f}h")


if __name__ == "__main__":
    main()
