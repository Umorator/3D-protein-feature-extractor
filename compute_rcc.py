"""Compute RCC vectors for every cached structure -> results_survey/rcc/{acc}.npy

Skips accessions that already have a cached vector (idempotent, resumable).
"""

from pathlib import Path

import numpy as np

from secretome3d.rcc import compute_rcc_from_pdb

STRUCT_DIR = Path("results_survey/structures")
OUT_DIR = Path("results_survey/rcc")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdbs = sorted(STRUCT_DIR.glob("*.pdb"))
    todo = [p for p in pdbs if not (OUT_DIR / f"{p.stem}.npy").exists()]
    print(f"{len(pdbs)} structures, {len(todo)} to process")
    for k, pdb in enumerate(todo, 1):
        try:
            res = compute_rcc_from_pdb(pdb)
            np.save(OUT_DIR / f"{pdb.stem}.npy", res.vector)
        except Exception as exc:
            print(f"  [skip] {pdb.stem}: {exc}")
        if k % 200 == 0:
            print(f"  {k}/{len(todo)}")
    print("done")


if __name__ == "__main__":
    main()
