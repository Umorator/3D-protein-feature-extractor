"""FASTA parsing utilities.

Supports UniProt-style headers so that accessions can be mapped to
AlphaFold DB entries, e.g.:
    >sp|P62807|APRE_BACSU Subtilisin E OS=Bacillus subtilis ...
Falls back to the first whitespace-delimited token as the ID.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ProteinRecord:
    """A single proteome entry."""

    record_id: str          # e.g. "APRE_BACSU" or whatever follows '>'
    accession: str | None   # UniProt accession, e.g. "P62807" (None if unknown)
    sequence: str
    description: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)


_UNIPROT_HEADER = re.compile(
    r"^(?:sp|tr)\|([A-Za-z0-9._-]+)\|([A-Za-z0-9._-]+)\s*(.*)$"
)


def parse_fasta(path: str) -> list[ProteinRecord]:
    """Parse a FASTA file into ProteinRecord objects."""
    records: list[ProteinRecord] = []
    header: str | None = None
    seq_lines: list[str] = []

    def flush() -> None:
        if header is None:
            return
        record_id, accession, description = _parse_header(header)
        seq = "".join(seq_lines).replace(" ", "").upper()
        if seq:
            records.append(
                ProteinRecord(record_id, accession, seq, description)
            )

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                header = line[1:]
                seq_lines = []
            else:
                seq_lines.append(line.strip())
    flush()
    return records


def _parse_header(header: str) -> tuple[str, str | None, str]:
    """Return (record_id, accession, description) for a FASTA header."""
    m = _UNIPROT_HEADER.match(header)
    if m:
        accession, name, description = m.group(1), m.group(2), m.group(3)
        return name, accession, description
    parts = header.split(None, 1)
    record_id = parts[0]
    description = parts[1] if len(parts) > 1 else ""
    return record_id, None, description
