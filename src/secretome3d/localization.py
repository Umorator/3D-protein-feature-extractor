"""Protein localization classification: secreted / membrane / cytoplasmic.

Priority order:
1. **Membrane (multi-pass)** — >= 2 predicted transmembrane helices. Checked
   first because a TM-anchor N-terminus looks like a signal peptide; with
   multiple helices the protein stays membrane-bound regardless.
2. **Secreted** — N-terminal signal peptide detected (Sec or Tat; see
   ``secretion.py``).
3. **Membrane (single-pass)** — a predicted TM helix outside the first
   ``sp_exclude`` residues (a single N-terminal helix is more likely a missed
   signal peptide).
4. **Cytoplasmic** — neither of the above.

A TM helix is a window of ``tm_window`` residues with mean Kyte-Doolittle
hydrophobicity >= ``tm_threshold``.

Same caveat as the SP filter: this is a transparent heuristic. Swap in
SignalP + TMHMM/DeepTMHMM output for publication-grade labels.
"""

from __future__ import annotations

from .proteome import ProteinRecord
from .secretion import classify_signal_peptide, _KD


def predict_tm_helices(
    sequence: str,
    tm_window: int = 19,
    tm_threshold: float = 1.6,
    sp_exclude: int = 50,
) -> list[tuple[int, int]]:
    """Return [(start, end)] of predicted TM helices (0-based).

    A stretch in the first ``sp_exclude`` residues counts as a TM helix only
    if a second helix exists elsewhere (bitopic proteins with N-terminal TM
    anchor are retained via the multi-helix rule).
    """
    kd = [_KD.get(aa, 0.0) for aa in sequence]
    helices: list[tuple[int, int]] = []
    i = 0
    n = len(sequence)
    while i <= n - tm_window:
        window = kd[i : i + tm_window]
        if sum(window) / tm_window >= tm_threshold:
            j = i + tm_window
            while j < n and kd[j] > 0:  # extend while hydrophobic
                j += 1
            helices.append((i, j))
            i = j
        else:
            i += 1
    return helices


def classify_localization(
    rec: ProteinRecord,
    tm_window: int = 19,
    tm_threshold: float = 1.6,
    sp_exclude: int = 50,
) -> str:
    """Classify a protein as 'secreted', 'membrane', or 'cytoplasmic'.

    Multi-pass membrane proteins are checked *before* the signal peptide: a
    protein with >= 2 TM helices stays membrane-bound even if its N-terminus
    looks like a signal peptide (the classic SP-vs-TM-anchor confounder).
    """
    helices = predict_tm_helices(rec.sequence, tm_window, tm_threshold, sp_exclude)
    if len(helices) >= 2:
        return "membrane"

    sp = classify_signal_peptide(rec)
    if sp.sp_type != "none":
        return "secreted"

    late_helices = [h for h in helices if h[0] >= sp_exclude]
    if late_helices:
        return "membrane"
    return "cytoplasmic"


def label_proteome(records: list[ProteinRecord]) -> dict[str, list[ProteinRecord]]:
    """Group proteome records by predicted localization class."""
    classes: dict[str, list[ProteinRecord]] = {
        "secreted": [],
        "membrane": [],
        "cytoplasmic": [],
    }
    for rec in records:
        classes[classify_localization(rec)].append(rec)
    return classes
