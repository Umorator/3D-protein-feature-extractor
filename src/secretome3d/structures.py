"""Structure acquisition.

Primary source: the AlphaFold Protein Structure Database (EBI), which already
hosts precomputed AlphaFold2 models for the UniProt reference proteomes —
including *Bacillus subtilis* and *E. coli* K-12. Structures are downloaded as
PDB files; pLDDT confidence scores are stored in the B-factor column.

Fallback/extensible: a pluggable interface for other predictors (ESMFold,
ColabFold) can be added by implementing ``StructureProvider``.
"""

from __future__ import annotations

import abc
import time
from pathlib import Path

import requests

AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"


class StructureProvider(abc.ABC):
    """Interface for structure sources."""

    @abc.abstractmethod
    def fetch(self, accession: str, out_dir: Path) -> Path | None:
        """Download a structure for a UniProt accession; return path or None."""


class AlphaFoldDBProvider(StructureProvider):
    """Fetch predicted structures from the AlphaFold DB.

    The DB API is queried first (it returns the current model URL), so this
    keeps working when the model file version changes.
    """

    def __init__(self, timeout: int = 60, retry_sleep: float = 3.0, request_sleep: float = 0.2):
        self.timeout = timeout
        self.retry_sleep = retry_sleep
        self.request_sleep = request_sleep
        self.session = requests.Session()

    def fetch(self, accession: str, out_dir: Path) -> Path | None:
        path = out_dir / f"{accession}.pdb"
        if path.exists():  # cache: don't re-download
            return path
        try:
            api = self.session.get(AFDB_API.format(acc=accession), timeout=self.timeout)
            if api.status_code == 404 or not api.text.strip():
                return None
            if api.status_code != 200:
                time.sleep(self.retry_sleep)
                api = self.session.get(AFDB_API.format(acc=accession), timeout=self.timeout)
                if api.status_code != 200:
                    return None
            pdb_url = api.json()[0].get("pdbUrl")
            if not pdb_url:
                return None
            resp = self.session.get(pdb_url, timeout=self.timeout)
            if resp.status_code != 200:
                time.sleep(self.retry_sleep)
                resp = self.session.get(pdb_url, timeout=self.timeout)
        except (requests.RequestException, ValueError, IndexError):
            return None
        if resp.status_code != 200 or "ATOM" not in resp.text:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(resp.text, encoding="utf-8")
        time.sleep(self.request_sleep)  # be polite to the API
        return path


def get_default_provider() -> StructureProvider:
    return AlphaFoldDBProvider()
