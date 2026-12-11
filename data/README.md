# Datasets

Public datasets used in AURA experiments. They are **not** tracked in git (see
root `.gitignore`); either run `python scripts/download_data.py` or download them
manually.

## Expected files

| File                | Bytes     | SHA256                                                          | Source |
|---------------------|-----------|-----------------------------------------------------------------|--------|
| `etth1.csv`         | 2,589,657 | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` | Zhou 2021 |
| `etth2.csv`         | 2,417,960 | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` | Zhou 2021 |
| `ettm1.csv`         | 10,360,719 | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` | Zhou 2021 |
| `sunspots.csv`      | 126,730   | `89f7a2e6044d4b5f50d1d5fad1a0987d971b3bef5861b8244586319d5bfc1e79` | SILSO |
| `nyc_taxi.csv`      | 265,771   | `d8fa6f7f0734bf5c8be12c52a94e20a82664c397d9dec4449156bd453d32856d` | Numenta NAB |

## Sources and licenses

- **ETT family (etth1, etth2, ettm1)** — Zhou et al. 2021 "Informer".
  Repository: https://github.com/zhouhaoyi/ETDataset
  License: Apache-2.0. Raw files under `ETT-small/`.

- **Sunspots** — Royal Observatory of Belgium (SILSO), monthly mean total sunspot
  number. https://www.sidc.be/SILSO/datafiles
  Licence: CC-BY-NC 4.0. Column schema: `year;month;decimal_date;count;std;n_obs;flag`.

- **NYC Taxi** — Numenta Anomaly Benchmark.
  https://github.com/numenta/NAB/blob/master/data/realKnownCause/nyc_taxi.csv
  License: AGPL-3.0.

## Automated download

```bash
python scripts/download_data.py
```

Downloads each file into `data/` and verifies its SHA256 against the table above.
Non-zero exit if any checksum mismatches.
