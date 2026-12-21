"""Phase 19bis - Extension n=10 des baselines modernes sur regime_switch_3.

Repond au caveat du reviewer : n=3 pour les Transformers est trop faible pour
conclure statistiquement. On refait les 3 Transformers (PatchTST, Informer,
Autoformer) avec 10 seeds sur la tache ou la comparaison est la plus serree
avec AURAv2 : regime_switch_3 (AURAv2-entropy 1.10 vs Informer 1.27 avec
p=0.30, Autoformer 1.20 avec p=0.53).

Budget : 3 modeles x 10 seeds = 30 runs x ~250s = ~2h CPU.
"""
from __future__ import annotations
import sys, pathlib, time, csv, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from src.config import Config
from src.data import chronological_split, get_series

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST, Informer, Autoformer
except ImportError as e:
    raise SystemExit(f"neuralforecast missing: {e}")

OUT = pathlib.Path("results/phase19bis")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "regime_switch_3"
MODELS = ("PatchTST", "Informer", "Autoformer")
SEEDS = tuple(range(1, 11))
INPUT = 64
H = 100


def build_model(name: str, seed: int):
    common = dict(
        h=H, input_size=INPUT, max_steps=200,
        scaler_type="standard", random_seed=seed,
        accelerator="cpu", enable_progress_bar=False,
        logger=False, enable_model_summary=False,
    )
    if name == "PatchTST":
        return PatchTST(**common, hidden_size=16, patch_len=16, stride=8,
                        n_heads=4, encoder_layers=2)
    if name == "Informer":
        return Informer(**common, hidden_size=16, n_head=2,
                        encoder_layers=2, decoder_layers=1)
    if name == "Autoformer":
        return Autoformer(**common, hidden_size=16, n_head=2,
                          encoder_layers=2, decoder_layers=1)
    raise ValueError(name)


def to_nf_frame(series: np.ndarray, uid: str) -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": uid,
        "ds": pd.date_range("2020-01-01", periods=len(series), freq="h"),
        "y": series.astype(np.float32),
    })


def run_one(model_name: str, seed: int) -> dict:
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = Config(task=TASK)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    train = np.concatenate([splits.train, splits.val]).astype(np.float32)
    df = to_nf_frame(train, uid="series")

    model = build_model(model_name, seed=seed)
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=df)

    test = splits.test.astype(np.float32)
    if len(test) < INPUT + H:
        raise RuntimeError(f"test too short: {len(test)}")
    starts = np.linspace(0, len(test) - INPUT - H, 32, dtype=int)
    errs = []
    for s in starts:
        ctx = test[s : s + INPUT]
        tgt = test[s + INPUT : s + INPUT + H]
        hist = to_nf_frame(np.concatenate([train, ctx]), uid="series")
        pred = nf.predict(df=hist)[model_name].to_numpy()
        errs.append(float(np.sqrt(np.mean((pred - tgt) ** 2))))
    rmse100 = float(np.mean(errs))
    return {"task": TASK, "model": model_name, "seed": seed,
            "auto_rmse_h100": rmse100, "wall_s": round(time.time() - t0, 1)}


FIELDS = ["task", "model", "seed", "auto_rmse_h100", "wall_s", "error"]


def save(rows):
    with (OUT / "phase19bis_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def main() -> None:
    t0 = time.time(); rows = []
    for name in MODELS:
        for seed in SEEDS:
            try:
                r = run_one(name, seed)
            except Exception as e:
                r = {"task": TASK, "model": name, "seed": seed,
                     "auto_rmse_h100": float("nan"),
                     "wall_s": round(time.time() - t0, 1),
                     "error": f"{type(e).__name__}: {e}"[:200]}
            err = r.get("error", "")
            print(f"  {name:>11s} s{seed:2d} | h100={r['auto_rmse_h100']:.3f} | "
                  f"{r['wall_s']}s{' | ERR: ' + err if err else ''}",
                  flush=True)
            rows.append(r)
            save(rows)
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
