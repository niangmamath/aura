"""Telecharge et verifie les datasets publics utilises par AURA.

Usage : python scripts/download_data.py

Chaque fichier est verifie par SHA256. Exit code != 0 si un checksum echoue.
"""
from __future__ import annotations
import hashlib, pathlib, sys, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

FILES = {
    "etth1.csv": (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    ),
    "etth2.csv": (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
        "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    ),
    "ettm1.csv": (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
        "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    ),
    "sunspots.csv": (
        "https://www.sidc.be/SILSO/INFO/snmtotcsv.php",
        "89f7a2e6044d4b5f50d1d5fad1a0987d971b3bef5861b8244586319d5bfc1e79",
    ),
    "nyc_taxi.csv": (
        "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv",
        "d8fa6f7f0734bf5c8be12c52a94e20a82664c397d9dec4449156bd453d32856d",
    ),
    "nab_ambient_temp.csv": (
        "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/ambient_temperature_system_failure.csv",
        "230b68ccca20f59d562afd5d24ad52939c9b784386bed0054018358bf9120581",
    ),
    "nab_machine_temp.csv": (
        "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv",
        "92bf5b87fc7f9bba8ca0b7ec63ccaac8cb4a1371a258e8c29a10ae9c018d82a4",
    ),
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    all_ok = True
    for name, (url, expected) in FILES.items():
        dest = DATA / name
        if dest.exists() and sha256(dest) == expected:
            print(f"OK (cached) : {name}")
            continue
        print(f"Downloading : {name}  <-  {url}")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            print(f"  FAILED : {e}")
            all_ok = False
            continue
        got = sha256(dest)
        if got != expected:
            print(f"  CHECKSUM MISMATCH : expected {expected}, got {got}")
            all_ok = False
        else:
            print(f"  verified")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
