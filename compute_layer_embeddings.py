"""Compute per-layer ESM-IF1 embeddings for all survey proteins.

Saves one array of shape (n_states, 512) per accession under
results_survey/embeddings_layers/. Only proteins present in the survey CSVs
are processed (the labeled subset used in the benchmarks); existing files are
skipped so the script is resumable.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from secretome3d.embeddings import embed_pdb_all_layers, load_model

BASE = Path("results_survey")
OUT_DIR = BASE / "embeddings_layers"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    accs = set()
    for csv_path in sorted(BASE.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        accs.update(df.loc[df.status == "ok", "accession"])
    pdbs = {p.stem: p for p in (BASE / "structures").glob("*.pdb")}
    todo = [pdbs[a] for a in sorted(accs) if a in pdbs
            and not (OUT_DIR / f"{a}.npy").exists()]
    print(f"{len(accs)} survey accessions, {len(todo)} to embed (all layers)")
    if not todo:
        return

    model, _ = load_model("cpu")
    for k, pdb in enumerate(todo, 1):
        try:
            arr = embed_pdb_all_layers(model, pdb)
            np.save(OUT_DIR / f"{pdb.stem}.npy", arr)
        except Exception as exc:
            print(f"  [skip] {pdb.stem}: {exc}")
        if k % 25 == 0:
            print(f"  {k}/{len(todo)} embedded")
    print("done")


if __name__ == "__main__":
    main()
