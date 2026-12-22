"""Recreate the tables from private source artifacts; keep historical rows separate."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", default=ROOT/"results", type=Path)
    args = p.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for module in ("src.baseline_eval", "src.report_metrics"):
        subprocess.run([sys.executable, "-m", module, "--data", str(data), "--out", str(out)],
                       cwd=ROOT, env=env, check=True)
    with (out/"metrics.csv").open() as f:
        rows = list(csv.reader(f))
    for path in (out/"lexical_metrics.csv", ROOT/"results/reference_metrics.csv"):
        with path.open() as f:
            rows.extend(list(csv.reader(f))[1:])
    with (out/"metrics.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"All paper, archived and newly computed metrics: {out/'metrics.csv'}")

if __name__ == "__main__":
    main()
