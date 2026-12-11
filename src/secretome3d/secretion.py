"""Secretion filtering via N-terminal signal peptide detection.

This module implements a transparent, rule-based classifier covering the two
main bacterial protein export routes:

* **Sec-type** signal peptides: a positively charged N-region, a hydrophobic
  H-region (>= 8 residues), and small uncharged residues near the cleavage
  site.
* **Tat-type** signal peptides: the twin-arginine (RR) motif within the first
  ~35 residues, plus a downstream hydrophobic region.

NOTE: This heuristic is intentionally simple and dependency-free so the tool
runs anywhere. For publication-grade filtering, replace it with SignalP 6.0
output (``--sp-file`` in the CLI accepts a SignalP TSV and bypasses the
heuristic entirely).
"""

from __future__ import annotations

from dataclasses import dataclass

from .proteome import ProteinRecord

# Kyte-Doolittle hydrophobicity scale
_KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

_HYDROPHOBIC = set("AILVFWMC")
_SMALL_UNCHARGED = set("AGSTC")
_POSITIVE = set("KR")


@dataclass
class SecretionHit:
    """Result of signal peptide screening for one protein."""

    record_id: str
    accession: str | None
    sp_type: str        # "Sec", "Tat", or "none"
    h_region_mean_kd: float | None
    n_positive_count: int
    has_tat_motif: bool
    sp_window: str      # the N-terminal window examined


def _longest_hydrophobic_run(window: str) -> int:
    longest = run = 0
    for aa in window:
        if aa in _HYDROPHOBIC:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return longest


def classify_signal_peptide(
    rec: ProteinRecord,
    window: int = 35,
    h_min_len: int = 8,
) -> SecretionHit:
    """Classify the N-terminus of a protein as Sec SP, Tat SP, or none."""
    w = rec.sequence[:window]
    n_region = rec.sequence[:5]
    n_pos = sum(1 for aa in n_region if aa in _POSITIVE)
    h_run = _longest_hydrophobic_run(w)
    kd_vals = [_KD.get(aa, 0.0) for aa in w]
    kd_mean = sum(kd_vals) / len(kd_vals) if kd_vals else None

    tat = "RR" in w and h_run >= h_min_len
    cleavage_like = any(aa in _SMALL_UNCHARGED for aa in rec.sequence[15:window])

    if tat:
        sp_type = "Tat"
    elif h_run >= h_min_len and n_pos >= 1 and cleavage_like:
        sp_type = "Sec"
    else:
        sp_type = "none"

    return SecretionHit(
        record_id=rec.record_id,
        accession=rec.accession,
        sp_type=sp_type,
        h_region_mean_kd=kd_mean,
        n_positive_count=n_pos,
        has_tat_motif=tat,
        sp_window=w,
    )


def filter_secreted(
    records: list[ProteinRecord],
    include_tat: bool = True,
) -> list[SecretionHit]:
    """Return hits classified as secreted (Sec, and Tat if enabled)."""
    hits = [classify_signal_peptide(r) for r in records]
    allowed = {"Sec"} | ({"Tat"} if include_tat else set())
    return [h for h in hits if h.sp_type in allowed]
