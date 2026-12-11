"""End-to-end pipeline orchestration."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .descriptors import compute_descriptors, compute_nterm_descriptors
from .proteome import parse_fasta
from .secretion import filter_secreted
from .structures import StructureProvider, get_default_provider


def run_pipeline(
    fasta_path: str,
    out_dir: str,
    provider: StructureProvider | None = None,
    max_proteins: int | None = None,
    include_tat: bool = True,
    label: str = "proteome",
) -> pd.DataFrame:
    """Run: proteome -> secretion filter -> structures -> descriptors.

    Returns a DataFrame with one row per processed protein. Structure files
    are cached under ``out_dir/structures``; results are written to
    ``out_dir/descriptors_<label>.csv``.
    """
    out = Path(out_dir)
    struct_dir = out / "structures"
    provider = provider or get_default_provider()

    records = parse_fasta(fasta_path)
    hits = filter_secreted(records, include_tat=include_tat)
    if max_proteins is not None:
        hits = hits[:max_proteins]

    rows: list[dict] = []
    for hit in hits:
        row = {
            "protein_id": hit.record_id,
            "accession": hit.accession,
            "sp_type": hit.sp_type,
            "structure_source": None,
            "status": "skipped_no_accession",
        }
        if hit.accession:
            pdb_path = provider.fetch(hit.accession, struct_dir)
            if pdb_path is not None:
                try:
                    desc = compute_descriptors(pdb_path)
                    row.update(desc.as_dict())
                    row["structure_source"] = "AlphaFoldDB"
                    row["status"] = "ok"
                except Exception as exc:  # noqa: BLE001
                    row["status"] = f"descriptor_error: {exc}"
            else:
                row["status"] = "no_structure_in_afdb"
        rows.append(row)

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"descriptors_{label}.csv", index=False)
    return df


def run_survey(
    fasta_path: str,
    out_dir: str,
    annotations_path: str,
    provider: StructureProvider | None = None,
    per_class: int = 300,
    seed: int = 42,
    label: str = "proteome",
    experimental_only: bool = False,
) -> pd.DataFrame:
    """Compare localization classes: secreted vs membrane vs cytoplasmic.

    Class assignment comes from UniProtKB (Swiss-Prot) subcellular-location
    annotations with evidence information, parsed by ``annotations.py`` —
    no sequence-based prediction is involved. Up to ``per_class`` proteins
    per class are sampled (all proteins are kept if fewer), structures are
    fetched, and descriptors computed. Returns a DataFrame with a
    ``localization`` column; results are written to
    ``out_dir/survey_<label>.csv``.
    """
    from .annotations import parse_annotations  # noqa: PLC0415

    out = Path(out_dir)
    struct_dir = out / "structures"
    provider = provider or get_default_provider()
    rng = random.Random(seed)

    labels = parse_annotations(annotations_path,
                               experimental_only=experimental_only)
    records = {r.accession: r for r in parse_fasta(fasta_path) if r.accession}
    classes: dict[str, list] = {"secreted": [], "membrane": [], "cytoplasmic": []}
    for acc, cls in labels.items():
        if cls in classes and acc in records:
            classes[cls].append(records[acc])

    sampled: list[tuple[str, object]] = []
    for cls, recs in classes.items():
        pick = recs if len(recs) <= per_class else rng.sample(recs, per_class)
        sampled.extend((cls, r) for r in pick)

    counts = {c: len(r) for c, r in classes.items()}
    print(f"Annotated class sizes (full proteome): {counts}")

    rows: list[dict] = []
    for cls, rec in sampled:
        row = {"protein_id": rec.record_id, "accession": rec.accession,
               "localization": cls, "status": "skipped"}
        pdb_path = provider.fetch(rec.accession, struct_dir)
        if pdb_path is not None:
            try:
                desc = compute_descriptors(pdb_path)
                row.update(desc.as_dict())
                row.update(compute_nterm_descriptors(pdb_path))
                row["status"] = "ok"
            except Exception as exc:  # noqa: BLE001
                row["status"] = f"descriptor_error: {exc}"
        else:
            row["status"] = "no_structure_in_afdb"
        rows.append(row)

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"survey_{label}.csv", index=False)
    return df
