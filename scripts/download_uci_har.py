"""Download UCI HAR (Human Activity Recognition, smartphone IMU) subject 1
and concatenate 6 activities into one time series for Phase 21.

Source: UCI ML repo id 240. Raw 50 Hz accelerometer signals, 30 subjects, 6
activities (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING,
LAYING). We take subject 1 and concatenate activities in a fixed order to
create one long signal with 5 abrupt regime switches. Uses total_acc_x.

Writes data/uci_har_subject1.csv with columns 'timestamp', 'value'.
Also writes data/uci_har_subject1_annot.csv with regime switch boundaries.
"""
from __future__ import annotations
import io, pathlib, sys, zipfile
import numpy as np
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

# Activity order chosen to maximize contrast between adjacent regimes:
# locomotion <-> static <-> locomotion ...
ACTIVITY_ORDER = [
    "WALKING",
    "SITTING",
    "WALKING_UPSTAIRS",
    "LAYING",
    "STANDING",
    "WALKING_DOWNSTAIRS",
]


def main() -> None:
    print(f"Downloading UCI HAR from {URL} ...", flush=True)
    with urllib.request.urlopen(URL) as resp:
        outer_bytes = resp.read()
    print(f"  got {len(outer_bytes)/1e6:.1f} MB (outer zip)", flush=True)

    # Outer zip contains an inner zip "UCI HAR Dataset.zip"
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
        with outer.open(inner_name) as inner_fp:
            inner_bytes = inner_fp.read()

    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as z:
        # Read activity labels: 1..6 -> name
        with z.open("UCI HAR Dataset/activity_labels.txt") as f:
            lbl_map = {}
            for line in f.read().decode().splitlines():
                i, name = line.strip().split(" ", 1)
                lbl_map[int(i)] = name
        name_to_id = {v: k for k, v in lbl_map.items()}

        # Train split (subject 1 is in train)
        with z.open("UCI HAR Dataset/train/y_train.txt") as f:
            y_train = [int(x) for x in f.read().decode().split()]
        with z.open("UCI HAR Dataset/train/subject_train.txt") as f:
            subj_train = [int(x) for x in f.read().decode().split()]

        # Raw 128-sample windows at 50 Hz (2.56 s per window, 50% overlap)
        with z.open(
            "UCI HAR Dataset/train/Inertial Signals/total_acc_x_train.txt"
        ) as f:
            raw = f.read().decode().split("\n")
            windows = []
            for line in raw:
                vals = [float(x) for x in line.split()]
                if len(vals) == 128:
                    windows.append(vals)

    if len(windows) != len(y_train):
        raise RuntimeError(
            f"window/label mismatch: {len(windows)} vs {len(y_train)}")

    # Pick subject 1 only
    subj = 1
    mask = [(s == subj) for s in subj_train]
    windows = [w for w, m in zip(windows, mask) if m]
    labels = [lab for lab, m in zip(y_train, mask) if m]
    print(f"  subject {subj}: {len(windows)} windows", flush=True)

    # Build signal by activity order. 50% overlap -> use first 64 of each win.
    out = []
    boundaries = []
    cursor = 0
    for activity in ACTIVITY_ORDER:
        act_id = name_to_id[activity]
        chunks = [w for w, lab in zip(windows, labels) if lab == act_id]
        if not chunks:
            print(f"  WARN: no windows for {activity}, skipping", flush=True)
            continue
        # Concat windows of this activity (use first 64 samples to avoid overlap)
        for w in chunks:
            out.extend(w[:64])
        boundaries.append((cursor, activity))
        cursor = len(out)
        print(f"  {activity}: {len(chunks)} windows -> {cursor} pts cumul",
              flush=True)
    boundaries.append((cursor, "END"))

    sig = np.array(out, dtype=np.float64)
    print(f"  total length: {len(sig)} pts @ 50 Hz = {len(sig)/50:.0f} s",
          flush=True)

    # Save signal
    csv_path = DATA / "uci_har_subject1.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("timestamp,value\n")
        for i, v in enumerate(sig):
            f.write(f"{i},{v:.6f}\n")
    print(f"  wrote {csv_path}", flush=True)

    # Save regime boundaries
    annot_path = DATA / "uci_har_subject1_annot.csv"
    with annot_path.open("w", encoding="utf-8") as f:
        f.write("sample,label\n")
        for s, lbl in boundaries:
            f.write(f"{s},{lbl}\n")
    print(f"  wrote {annot_path} ({len(boundaries)} boundaries)", flush=True)


if __name__ == "__main__":
    main()
