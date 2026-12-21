"""Download MIT-BIH Atrial Fibrillation Database (afdb) record(s) for Phase 20.

Why afdb: 23 long-term ECGs (~10h each) with natural N (normal sinus) <-> AFib
regime transitions annotated. Fits AURA's requirement of structured recurrent
non-stationarity much better than concatenating independent PhysioNet 2017
recordings (which would create stitching artefacts).

We fetch 1 record, keep the first channel, downsample 250 Hz -> 100 Hz, and
save as data/ecg_afib_<id>.csv with two columns: 'timestamp' (step index),
'value' (z-normalised ECG amplitude). Annotation events are saved alongside
in data/ecg_afib_<id>_annot.csv with columns 'sample' and 'label'.
"""
from __future__ import annotations
import pathlib, sys
import numpy as np

try:
    import wfdb
except ImportError:
    raise SystemExit("pip install wfdb")

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# Record 04015: 10 hours, mixed N/AFib. Public on PhysioNet, small enough.
RECORDS = ["04015"]


def download(record_id: str, n_seconds: int = 600) -> None:
    """Fetch record, keep first channel, downsample to 100 Hz, save first
    n_seconds seconds (default 10 min = 60000 samples at 100 Hz)."""
    print(f"Fetching MIT-BIH afdb record {record_id}...", flush=True)
    sig, fields = wfdb.rdsamp(record_id, pn_dir="afdb/1.0.0", sampto=250 * n_seconds)
    ann = wfdb.rdann(record_id, "atr", pn_dir="afdb/1.0.0", sampto=250 * n_seconds)

    x = sig[:, 0].astype(np.float64)
    # Downsample 250 Hz -> 100 Hz by taking every 2.5th sample (interp)
    orig_t = np.arange(len(x)) / 250.0
    new_t = np.arange(0, orig_t[-1], 1.0 / 100.0)
    x_ds = np.interp(new_t, orig_t, x)
    x_ds = (x_ds - x_ds.mean()) / (x_ds.std() + 1e-8)

    out = DATA / f"ecg_afib_{record_id}.csv"
    with out.open("w", encoding="utf-8") as f:
        f.write("timestamp,value\n")
        for i, v in enumerate(x_ds):
            f.write(f"{i},{v:.6f}\n")
    print(f"  wrote {out} ({len(x_ds)} pts, {len(x_ds)/100.0:.0f}s @ 100 Hz)",
          flush=True)

    # annotations: rhythm change markers are in aux_note with text like "(AFIB"
    out2 = DATA / f"ecg_afib_{record_id}_annot.csv"
    rows = []
    for samp, aux in zip(ann.sample, ann.aux_note):
        if aux:
            new_samp = int(samp * 100 / 250)  # scale to new rate
            rows.append((new_samp, aux.strip("\x00")))
    with out2.open("w", encoding="utf-8") as f:
        f.write("sample,label\n")
        for s, lbl in rows:
            f.write(f"{s},{lbl}\n")
    print(f"  wrote {out2} ({len(rows)} rhythm annotations)", flush=True)


def main() -> None:
    for rid in RECORDS:
        download(rid, n_seconds=600)


if __name__ == "__main__":
    main()
