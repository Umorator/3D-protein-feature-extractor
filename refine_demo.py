"""Refinement demo: AMBER14 minimization on representative proteins.

Selects a few proteins per localization class from the survey results,
refines them with OpenMM, and writes a before/after validation table.

Usage: python refine_demo.py [n_per_class]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from secretome3d.annotations import parse_annotations
from secretome3d.refinement import refine_pdb

BASE = Path(__file__).parent / "results_survey"
DATA = Path(__file__).parent / "data"
OUT = BASE / "refined"


def main(n_per_class: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    frames = []
    for csv_path in sorted(BASE.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        df = df[df["status"] == "ok"]
        organism = csv_path.stem.replace("survey_", "")
        df["organism"] = organism
        labels = parse_annotations(str(DATA / f"{organism}_annotations.tsv"))
        df["true_class"] = df["accession"].map(labels)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["true_class"])

    picks = (
        df.groupby(["organism", "true_class"])
        .apply(lambda g: g.nsmallest(n_per_class, "n_residues"), include_groups=False)
        .reset_index()
    )

    rows = []
    for _, row in picks.iterrows():
        pdb_in = BASE / "structures" / f"{row['accession']}.pdb"
        pdb_out = OUT / f"{row['accession']}_refined.pdb"
        if not pdb_in.exists():
            continue
        if pdb_out.exists():
            continue  # already refined in a previous run
        try:
            stats = refine_pdb(pdb_in, pdb_out)
        except Exception as exc:  # noqa: BLE001
            print(f"  refinement failed for {row['accession']}: {exc}")
            continue
        rows.append({
            "organism": row["organism"],
            "protein_id": row["protein_id"],
            "accession": row["accession"],
            "true_class": row["true_class"],
            **stats,
        })
        print(f"  refined {row['protein_id']} ({row['true_class']})")

    out = pd.DataFrame(rows)
    out.to_csv(BASE / "refinement_validation.csv", index=False)
    cols = [
        "protein_id", "true_class", "clashes_before", "clashes_after",
        "rama_favored_before", "rama_favored_after", "ca_rmsd_a",
    ]
    print("\n", out[cols].to_string(index=False))
    print(f"\nSaved {BASE / 'refinement_validation.csv'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
