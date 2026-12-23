"""Pull output files from the last Kaggle kernel run and place them in
`results/` locally.

Uses the `kaggle` CLI, which reads credentials from `~/.kaggle/kaggle.json`.
Usage:
    pip install kaggle
    python scripts/pull_kaggle_output.py                # default kernel slug
    python scripts/pull_kaggle_output.py <user>/<kernel-slug>

Downloaded files go to a tmp dir, then the phase*_raw.csv files get moved to
results/<phase>/ at repo root. Any pre-existing file is overwritten.
"""
from __future__ import annotations
import pathlib, shutil, subprocess, sys, tempfile

DEFAULT_KERNEL = "mamathyacineniang/run-aura-from-vs-code"


def main() -> None:
    kernel = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_KERNEL
    repo_root = pathlib.Path(__file__).resolve().parents[1]

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = pathlib.Path(tmp_str)
        print(f"Pulling output of {kernel} into {tmp} ...", flush=True)
        r = subprocess.run(
            [sys.executable, "-m", "kaggle", "kernels", "output", kernel, "-p", str(tmp)],
            capture_output=True, text=True,
        )
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            print("kaggle CLI failed. Install with `pip install kaggle` and "
                  "ensure ~/.kaggle/kaggle.json has a valid legacy API key.",
                  file=sys.stderr)
            sys.exit(r.returncode)

        # Find all phase*_raw.csv anywhere in the downloaded tree, move each
        # to results/<phase>/ at repo root.
        moved = 0
        for src in tmp.rglob("phase*_raw.csv"):
            # Parent folder is typically `phaseNN/`
            phase_dir = src.parent.name
            dst_dir = repo_root / "results" / phase_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            shutil.copy2(src, dst)
            print(f"  wrote {dst.relative_to(repo_root)}", flush=True)
            moved += 1

        if moved == 0:
            print("No phase*_raw.csv found in the kernel output.",
                  file=sys.stderr)
            sys.exit(1)

        # Also copy any run.log if present, under the same phase folder.
        for src in tmp.rglob("run.log"):
            phase_dir = src.parent.name
            dst_dir = repo_root / "results" / phase_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / "run.log")
            print(f"  wrote {(dst_dir / 'run.log').relative_to(repo_root)}",
                  flush=True)

        print(f"Done: {moved} CSV file(s) placed under results/.", flush=True)


if __name__ == "__main__":
    main()
