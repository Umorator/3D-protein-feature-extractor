"""Curated localization labels from UniProt annotations.

Parses a UniProt TSV export (fields: accession, id, cc_subcellular_location,
keyword) into localization classes. Used as ground truth to (a) label proteins
for clustering and (b) benchmark the built-in heuristic classifier.

Priority rules:
1. **membrane** — keyword "Transmembrane" or a membrane subcellular location.
   (Membrane proteins often also carry a signal peptide; the membrane anchor
   wins because the protein stays membrane-bound.)
2. **secreted** — keyword "Signal" or subcellular location "Secreted".
3. **cytoplasmic** — subcellular location "Cytoplasm".
Everything else is left unannotated (None) and excluded from benchmark
comparisons.
"""

from __future__ import annotations

import csv


def parse_annotations(tsv_path: str) -> dict[str, str | None]:
    """Return {accession: localization|'secreted'|'membrane'|'cytoplasmic'|None}."""
    labels: dict[str, str | None] = {}
    with open(tsv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            acc = row["Entry"].strip()
            subcell = (row.get("Subcellular location [CC]") or "").lower()
            keywords = (row.get("Keywords") or "").lower()
            labels[acc] = _label_from(subcell, keywords)
    return labels


def _label_from(subcell: str, keywords: str) -> str | None:
    has_tm = "transmembrane" in keywords or "transmembrane helix" in subcell
    is_membrane = has_tm or ("membrane" in subcell and "secreted" not in subcell)
    if is_membrane:
        return "membrane"
    if "secreted" in subcell or "signal" in keywords:
        return "secreted"
    if "cytoplasm" in subcell or "cytoplasm" in keywords:
        return "cytoplasmic"
    return None
