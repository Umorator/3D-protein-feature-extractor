"""Solvent-accessible surface area (SASA) via the Shrake-Rupley algorithm.

Pure numpy implementation with a cell-list neighbor search — no external
structural biology dependencies. Probe radius 1.4 Å (water), Fibonacci-sphere
sample points per atom.

Reference: Shrake & Rupley (1973) J. Mol. Biol. 79, 351-371.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# van der Waals radii (Å) by element (AlphaFold PDBs contain no hydrogens)
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
_DEFAULT_VDW = 1.70

PROBE_RADIUS = 1.4

# Maximum ASA per residue (Tien et al. 2013) for relative ASA normalization
MAX_ASA = {
    "ALA": 121, "ARG": 265, "ASN": 187, "ASP": 187, "CYS": 148,
    "GLN": 214, "GLU": 214, "GLY": 97,  "HIS": 216, "ILE": 195,
    "LEU": 191, "LYS": 230, "MET": 203, "PHE": 228, "PRO": 154,
    "SER": 143, "THR": 163, "TRP": 264, "TYR": 255, "VAL": 165,
}

_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

HYDROPHOBIC_1L = set("AILVFWMC")
CHARGED_1L = set("DEKRH")


class AtomTable:
    """Parsed ATOM records of a PDB file."""

    def __init__(self, coords, elements, resnames, resseqs):
        self.coords = coords          # (n, 3)
        self.elements = elements      # (n,)
        self.resnames = resnames      # (n,)
        self.resseqs = resseqs        # (n,)

    @property
    def n(self) -> int:
        return len(self.coords)


def parse_atoms(pdb_path: str | Path) -> AtomTable:
    """Parse all ATOM records (all atoms, not only CA)."""
    coords, elements, resnames, resseqs = [], [], [], []
    with open(pdb_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            element = line[76:78].strip() or line[12:16].strip()[:1]
            elements.append(element)
            resnames.append(line[17:20].strip())
            resseqs.append(int(line[22:26]))
    if not coords:
        raise ValueError(f"No atoms found in {pdb_path}")
    return AtomTable(
        np.asarray(coords),
        np.asarray(elements),
        np.asarray(resnames),
        np.asarray(resseqs),
    )


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Approximately uniform points on the unit sphere."""
    k = np.arange(n_points)
    z = 1.0 - (2.0 * k + 1.0) / n_points
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def shrake_rupley(atoms: AtomTable, n_points: int = 92) -> np.ndarray:
    """Per-atom SASA in Å²."""
    coords = atoms.coords
    n = atoms.n
    radii = np.array(
        [VDW_RADII.get(e, _DEFAULT_VDW) + PROBE_RADIUS for e in atoms.elements]
    )
    sphere = _fibonacci_sphere(n_points)
    sasa = np.zeros(n)

    # Cell list neighbor search
    cell_size = radii.max() * 2.0
    cell_idx = np.floor(coords / cell_size).astype(int)
    cells: dict[tuple[int, int, int], list[int]] = {}
    for i, c in enumerate(cell_idx):
        cells.setdefault(tuple(c), []).append(i)

    neighbor_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    ]

    for i in range(n):
        center = tuple(cell_idx[i])
        nbrs = []
        for off in neighbor_offsets:
            cell = (center[0] + off[0], center[1] + off[1], center[2] + off[2])
            nbrs.extend(cells.get(cell, []))
        nbrs = np.array(nbrs, dtype=int)
        nbrs = nbrs[nbrs != i]
        if len(nbrs):
            d2 = ((coords[nbrs] - coords[i]) ** 2).sum(axis=1)
            mask = d2 < (radii[i] + radii[nbrs]) ** 2
            nbrs = nbrs[mask]
        points = coords[i] + sphere * radii[i]
        if len(nbrs) == 0:
            sasa[i] = 4.0 * np.pi * radii[i] ** 2
            continue
        buried = np.zeros(n_points, dtype=bool)
        for j in nbrs:
            d2p = ((points - coords[j]) ** 2).sum(axis=1)
            buried |= d2p < radii[j] ** 2
            if buried.all():
                break
        sasa[i] = 4.0 * np.pi * radii[i] ** 2 * (~buried).mean()
    return sasa


def residue_sasa(atoms: AtomTable, atom_sasa: np.ndarray) -> dict:
    """Aggregate per-atom SASA into per-residue arrays.

    Returns dict with keys: resseq (unique residue indices), sasa, rel_sasa,
    aa1 (one-letter codes).
    """
    order = np.argsort(atoms.resseqs, kind="stable")
    resseqs = atoms.resseqs[order]
    sasa_sorted = atom_sasa[order]
    resnames = atoms.resnames[order]

    unique, first_idx = np.unique(resseqs, return_index=True)
    res_sasa = np.add.reduceat(sasa_sorted, first_idx)
    res_names = resnames[first_idx]
    max_asa = np.array([MAX_ASA.get(r, 200.0) for r in res_names])
    aa1 = np.array([_AA3_TO_1.get(r, "X") for r in res_names])
    return {
        "resseq": unique,
        "sasa": res_sasa,
        "rel_sasa": res_sasa / max_asa,
        "aa1": aa1,
    }


def sequence_from_atoms(atoms: AtomTable) -> str:
    """One-letter sequence reconstructed from PDB residue names (CA order)."""
    _, first_idx = np.unique(atoms.resseqs, return_index=True)
    resnames = atoms.resnames[np.sort(first_idx)]
    return "".join(_AA3_TO_1.get(r, "X") for r in resnames)
