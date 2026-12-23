"""Download MIT-BIH Arrhythmia Database (mitdb) records with contrasting
rhythms and build a semi-synthetic multi-pathology ECG for Phase 22.

We take 3 records with VERY different rhythm signatures:
- 100: normal sinus rhythm (NSR), clean baseline
- 207: ventricular arrhythmia with wide QRS and ectopic beats
- 232: atrial pacing (regular pacemaker spikes)

For each record: first 3 min @ 360 Hz downsampled to 100 Hz = 18000 pts,
z-normalized SEPARATELY (to amplify the regime contrast, vs afdb where
within-record statistics stayed similar). Then concatenated in order NSR ->
arrhythmia -> paced -> arrhythmia -> NSR (zigzag ordering to test backward
and forward transitions). Total ~90000 pts, 15 min.

This is where Phase 20 failed: afdb N<->AFib transitions were too subtle.
Here each regime has an unambiguous QRS morphology AURA should latch onto.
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

# (record_id, label) - zigzag order to create 4 regime transitions
SEGMENTS = [
    ("100", "NSR"),
    ("207", "arrhythmia"),
    ("232", "paced"),
    ("207", "arrhythmia"),
    ("100", "NSR"),
]

SECONDS_PER_SEGMENT = 180  # 3 min each
SRC_FS = 360  # mitdb native
DST_FS = 100  # target


def fetch_segment(record_id: str, n_seconds: int) -> np.ndarray:
    """Fetch first n_seconds of a mitdb record, channel 0, downsample to DST_FS,
    z-normalize."""
    print(f"  fetching mitdb/{record_id} ({n_seconds}s)...", flush=True)
    sig, _ = wfdb.rdsamp(
        record_id, pn_dir="mitdb/1.0.0", sampto=SRC_FS * n_seconds
    )
    x = sig[:, 0].astype(np.float64)
    # Downsample 360 -> 100 via interp
    orig_t = np.arange(len(x)) / SRC_FS
    new_t = np.arange(0, orig_t[-1], 1.0 / DST_FS)
    x_ds = np.interp(new_t, orig_t, x)
    # Per-segment z-score to amplify regime contrast
    x_ds = (x_ds - x_ds.mean()) / (x_ds.std() + 1e-8)
    return x_ds


def main() -> None:
    all_vals = []
    boundaries = []
    cursor = 0
    for record_id, label in SEGMENTS:
        seg = fetch_segment(record_id, SECONDS_PER_SEGMENT)
        all_vals.extend(seg)
        boundaries.append((cursor, f"{record_id}-{label}"))
        cursor = len(all_vals)
        print(f"    + {len(seg)} pts -> cumul {cursor}", flush=True)
    boundaries.append((cursor, "END"))

    sig = np.array(all_vals, dtype=np.float64)
    print(f"total: {len(sig)} pts @ {DST_FS} Hz = {len(sig)/DST_FS:.0f}s",
          flush=True)

    out = DATA / "ecg_multipatho.csv"
    with out.open("w", encoding="utf-8") as f:
        f.write("timestamp,value\n")
        for i, v in enumerate(sig):
            f.write(f"{i},{v:.6f}\n")
    print(f"wrote {out}", flush=True)

    annot = DATA / "ecg_multipatho_annot.csv"
    with annot.open("w", encoding="utf-8") as f:
        f.write("sample,label\n")
        for s, lbl in boundaries:
            f.write(f"{s},{lbl}\n")
    print(f"wrote {annot} ({len(boundaries)} boundaries)", flush=True)


if __name__ == "__main__":
    main()
