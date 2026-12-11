"""Localization labels from UniProtKB (Swiss-Prot) annotations.

Parses a UniProt TSV export (fields: Entry, Entry Name,
"Subcellular location [CC]", Keywords) into localization classes, keeping the
evidence information carried in the subcellular-location comment (ECO codes,
e.g. ``{ECO:0000269|PubMed:23861817}`` = experimental evidence).

Priority rules:
1. **membrane** — keyword "Transmembrane" or a membrane subcellular location.
   (Membrane proteins often also carry a signal peptide; the membrane anchor
   wins because the protein stays membrane-bound.)
2. **secreted** — keyword "Signal" or subcellular location "Secreted".
3. **cytoplasmic** — subcellular location "Cytoplasm".
Everything else is left unannotated (None) and excluded.

ECO:0000269 marks experimental evidence for the *whole* subcellular-location
comment; treating "any ECO:0000269 in the comment" as experimental is an
approximation (a comment can mix evidence types across statements).
"""

from __future__ import annotations

import csv

EXPERIMENTAL_ECO = "ECO:0000269"


def parse_annotations(
    tsv_path: str, experimental_only: bool = False
) -> dict[str, str | None]:
    """Return {accession: localization|'secreted'|'membrane'|'cytoplasmic'|None}.

    With ``experimental_only=True`` only annotations carrying experimental
    evidence (ECO:0000269) are kept.
    """
    labels: dict[str, str | None] = {}
    with open(tsv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            acc = row["Entry"].strip()
            subcell = row.get("Subcellular location [CC]") or ""
            keywords = (row.get("Keywords") or "").lower()
            label = _label_from(subcell.lower(), keywords)
            if experimental_only and label is not None:
                if EXPERIMENTAL_ECO not in subcell:
                    label = None
            labels[acc] = label
    return labels


def annotation_evidence_counts(tsv_path: str) -> dict[str, dict[str, int]]:
    """Per-class counts of total vs experimental (ECO:0000269) annotations."""
    full = parse_annotations(tsv_path)
    exp = parse_annotations(tsv_path, experimental_only=True)
    classes = ("secreted", "membrane", "cytoplasmic")
    return {
        cls: {
            "annotated": sum(1 for v in full.values() if v == cls),
            "experimental": sum(1 for v in exp.values() if v == cls),
        }
        for cls in classes
    }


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
