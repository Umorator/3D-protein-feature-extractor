"""Recompute descriptors for all cached structures (no network needed).

Backfills both the full-protein descriptors and the n50_* N-terminal block
(first 50 residues: ~30 aa average signal peptide + 20 aa of the mature
N-terminus) into every survey CSV.
"""

from pathlib import Path

import pandas as pd

from secretome3d.descriptors import compute_descriptors, compute_nterm_descriptors

BASE = Path(__file__).parent / "results_survey"

for csv_path in sorted(BASE.glob("survey_*.csv")):
    df = pd.read_csv(csv_path)
    for i, row in df.iterrows():
        if row["status"] != "ok":
            continue
        pdb = BASE / "structures" / f"{row['accession']}.pdb"
        if not pdb.exists():
            df.at[i, "status"] = "missing_cached_structure"
            continue
        try:
            desc = compute_descriptors(pdb)
            for k, v in desc.as_dict().items():
                df.at[i, k] = v
            for k, v in compute_nterm_descriptors(pdb).items():
                df.at[i, k] = v
        except Exception as exc:  # noqa: BLE001
            df.at[i, "status"] = f"descriptor_error: {exc}"
    df.to_csv(csv_path, index=False)
    n_ok = (df["status"] == "ok").sum()
    print(f"{csv_path.name}: recomputed {n_ok} proteins")
