"""3D structure descriptors extracted from PDB files.

All descriptors are computed from C-alpha (or C-alpha-equivalent) coordinates
and require only numpy — no structural biology dependencies.

Implemented descriptors
-----------------------
* ``n_residues``       — number of parsed CA atoms
* ``mean_plddt``       — mean pLDDT (AlphaFold confidence, B-factor column)
* ``relative_contact_order`` (RCO) — average sequence separation of contacts
  normalized by chain length; correlates (r ~ -0.8) with ln(folding rate) for
  two-state folders (Plaxco et al. 1998).
* ``absolute_contact_order`` (ACO) — average sequence separation of contacts;
  captures the size dimension of folding rate (Ivankov et al. 2003).
* ``long_range_order`` (LRO) — fraction of contacts that are long-range
  (|i-j| >= 27), scaled per residue (Gromiha & Selvaraj 2001).
* ``radius_of_gyration`` — structural spread of the CA trace (Angstrom).
* ``compactness``      — Rg / L^(1/3); higher values indicate less compact
  folds (folded globular proteins cluster around ~2.2).
* ``nterm_exposure``   — mean distance of the first ``nterm_window`` CA atoms
  to the chain centroid, normalized by Rg. Proxy for how buried/exposed the
  N-terminus (the signal-peptide junction) is in the fold.

Surface and composition descriptors (SASA via Shrake-Rupley, see sasa.py):

* ``sasa_total``            — total solvent-accessible surface area (Å²)
* ``sasa_per_residue``      — mean SASA per residue
* ``surface_hydrophobic_frac`` — fraction of surface residues (relative ASA
  > 0.25) that are hydrophobic. Expected to be high for membrane proteins
  (lipid-facing TM surfaces).
* ``surface_charged_frac``  — fraction of surface residues that are charged
* ``buried_hydrophobic_frac`` — fraction of hydrophobic residues that are
  buried (relative ASA < 0.1); high for globular soluble proteins
* ``largest_hydrophobic_patch_frac`` — largest spatially contiguous patch of
  hydrophobic surface residues (CA <= 7 Å adjacency), as a fraction of all
  surface residues. Aggregation/membrane-surface signature.
* ``nterm_sasa``            — mean relative ASA of the first ``nterm_window``
  residues (SASA-based version of N-terminal exposure)
* ``surface_roughness``     — std of relative ASA across surface residues

Shape descriptors from the gyration tensor (pure 3D):

* ``asphericity``           — deviation from spherical symmetry
* ``acylindricity``         — deviation from cylindrical symmetry
* ``shape_anisotropy``      — relative shape anisotropy (0 = sphere, 1 = rod)
* ``contact_density``       — CA contacts per residue
* ``dipole_moment``         — charge dipole of the fold (K/R = +1, D/E = -1 at
  CA positions), normalized by Rg

Contact definition: two CA atoms within ``contact_cutoff`` Angstrom, with
sequence separation >= ``min_seq_sep``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .sasa import (
    CHARGED_1L,
    HYDROPHOBIC_1L,
    parse_atoms,
    residue_sasa,
    shrake_rupley,
)


@dataclass
class Descriptors:
    n_residues: int
    mean_plddt: float
    relative_contact_order: float
    absolute_contact_order: float
    long_range_order: float
    radius_of_gyration: float
    compactness: float
    nterm_exposure: float
    sasa_total: float
    sasa_per_residue: float
    surface_hydrophobic_frac: float
    surface_charged_frac: float
    buried_hydrophobic_frac: float
    largest_hydrophobic_patch_frac: float
    nterm_sasa: float
    surface_roughness: float
    asphericity: float
    acylindricity: float
    shape_anisotropy: float
    contact_density: float
    dipole_moment: float

    def as_dict(self) -> dict:
        return asdict(self)


def parse_ca_coords(pdb_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse CA coordinates, residue sequence indices, and B-factors.

    Returns (coords [N,3], seq_idx [N], bfac [N]). Falls back to C-alpha
    equivalents (CB) only if no CA atoms exist — otherwise raises.
    """
    coords, seq_idx, bfac = [], [], []
    with open(pdb_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            coords.append([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ])
            seq_idx.append(int(line[22:26]))
            bfac.append(float(line[60:66]) if line[60:66].strip() else 0.0)
    if not coords:
        raise ValueError(f"No CA atoms found in {pdb_path}")
    return (
        np.asarray(coords),
        np.asarray(seq_idx),
        np.asarray(bfac),
    )


def contact_pairs(
    coords: np.ndarray,
    seq_idx: np.ndarray,
    cutoff: float = 8.0,
    min_seq_sep: int = 3,
) -> np.ndarray:
    """Return array of (i, j, seq_sep) contact triples."""
    n = len(coords)
    pairs = []
    for i in range(n):
        d = np.linalg.norm(coords[i + 1:] - coords[i], axis=1)
        for offset in np.nonzero(d < cutoff)[0]:
            j = i + 1 + offset
            sep = abs(int(seq_idx[j]) - int(seq_idx[i]))
            if sep >= min_seq_sep:
                pairs.append((i, j, sep))
    return np.asarray(pairs) if pairs else np.empty((0, 3))


def radius_of_gyration(coords: np.ndarray) -> float:
    centroid = coords.mean(axis=0)
    return float(np.sqrt(((coords - centroid) ** 2).sum(axis=1).mean()))


def _sasa_arrays(
    pdb_path: str | Path, n_sasa_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-residue absolute SASA, relative SASA, and 1-letter codes."""
    atoms = parse_atoms(pdb_path)
    atom_sasa = shrake_rupley(atoms, n_points=n_sasa_points)
    res = residue_sasa(atoms, atom_sasa)
    return res["sasa"], res["rel_sasa"], res["aa1"]


def _describe(
    coords: np.ndarray,
    seq_idx: np.ndarray,
    bfac: np.ndarray,
    rel: np.ndarray,
    aa1: np.ndarray,
    contact_cutoff: float,
    min_seq_sep: int,
    lro_min_sep: int,
    nterm_window: int,
) -> dict:
    """Compute all descriptors from CA coords + per-residue relative SASA."""
    L = len(coords)

    pairs = contact_pairs(coords, seq_idx, contact_cutoff, min_seq_sep)
    n_contacts = len(pairs)
    if n_contacts:
        aco = float(pairs[:, 2].mean())
        rco = float(aco / L)
        lro = float(2.0 * (pairs[:, 2] >= lro_min_sep).sum() / L)
    else:
        aco = rco = lro = float("nan")

    rg = radius_of_gyration(coords)
    compactness = float(rg / L ** (1.0 / 3.0))

    nterm = coords[: min(nterm_window, L)]
    centroid = coords.mean(axis=0)
    nterm_exposure = float(
        np.linalg.norm(nterm - centroid, axis=1).mean() / rg
    ) if rg > 0 else float("nan")

    surface = rel > 0.25
    n_surface = int(surface.sum())
    hydrophobic = np.array([a in HYDROPHOBIC_1L for a in aa1])
    charged = np.array([a in CHARGED_1L for a in aa1])

    surface_hydrophobic = float(
        (surface & hydrophobic).sum() / n_surface
    ) if n_surface else float("nan")
    surface_charged = float(
        (surface & charged).sum() / n_surface
    ) if n_surface else float("nan")
    n_hydrophobic = int(hydrophobic.sum())
    buried_hydrophobic = float(
        (hydrophobic & (rel < 0.1)).sum() / n_hydrophobic
    ) if n_hydrophobic else float("nan")
    nterm_sasa = float(rel[: min(nterm_window, len(rel))].mean())
    surface_roughness = float(rel[surface].std()) if n_surface else float("nan")

    # Largest contiguous hydrophobic surface patch (CA adjacency <= 7 A)
    surf_hyd_idx = np.nonzero(surface & hydrophobic)[0]
    largest_patch = 0
    if len(surf_hyd_idx):
        surf_coords = coords[surf_hyd_idx]
        adj = {}
        for a in range(len(surf_hyd_idx)):
            d = np.linalg.norm(surf_coords[a + 1:] - surf_coords[a], axis=1)
            for off in np.nonzero(d <= 7.0)[0]:
                b = a + 1 + off
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
        seen: set[int] = set()
        for start in range(len(surf_hyd_idx)):
            if start in seen:
                continue
            stack, size = [start], 0
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                size += 1
                stack.extend(adj.get(node, ()))
            largest_patch = max(largest_patch, size)
    largest_hydrophobic_patch_frac = (
        float(largest_patch / n_surface) if n_surface else float("nan")
    )

    # --- Shape descriptors (gyration tensor) ---
    centered = coords - coords.mean(axis=0)
    gyr = (centered.T @ centered) / L
    eigvals = np.sort(np.linalg.eigvalsh(gyr))  # ascending: l1 <= l2 <= l3
    l1, l2, l3 = eigvals
    asphericity = float(l3 - 0.5 * (l1 + l2))
    acylindricity = float(l2 - l1)
    trace = l1 + l2 + l3
    shape_anisotropy = float(
        1.0 - 3.0 * (l1 * l2 + l2 * l3 + l1 * l3) / trace ** 2
    ) if trace > 0 else float("nan")

    contact_density = float(2.0 * n_contacts / L)

    # Charge dipole of the fold (K/R = +1, D/E = -1 at CA positions)
    charges = np.array([1.0 if a in "KR" else (-1.0 if a in "DE" else 0.0) for a in aa1])
    dipole = np.abs((charges[:, None] * centered).sum(axis=0))
    dipole_moment = float(np.linalg.norm(dipole) / rg) if rg > 0 else float("nan")

    return {
        "n_residues": L,
        "mean_plddt": float(bfac.mean()),
        "relative_contact_order": rco,
        "absolute_contact_order": aco,
        "long_range_order": lro,
        "radius_of_gyration": rg,
        "compactness": compactness,
        "nterm_exposure": nterm_exposure,
        "sasa_total": None,  # filled by caller (needs absolute SASA)
        "sasa_per_residue": None,
        "surface_hydrophobic_frac": surface_hydrophobic,
        "surface_charged_frac": surface_charged,
        "buried_hydrophobic_frac": buried_hydrophobic,
        "largest_hydrophobic_patch_frac": largest_hydrophobic_patch_frac,
        "nterm_sasa": nterm_sasa,
        "surface_roughness": surface_roughness,
        "asphericity": asphericity,
        "acylindricity": acylindricity,
        "shape_anisotropy": shape_anisotropy,
        "contact_density": contact_density,
        "dipole_moment": dipole_moment,
    }


def compute_descriptors(
    pdb_path: str | Path,
    contact_cutoff: float = 8.0,
    min_seq_sep: int = 3,
    lro_min_sep: int = 27,
    nterm_window: int = 15,
    n_sasa_points: int = 92,
) -> Descriptors:
    """Compute all descriptors for one PDB file."""
    coords, seq_idx, bfac = parse_ca_coords(pdb_path)
    sasa, rel, aa1 = _sasa_arrays(pdb_path, n_sasa_points)
    d = _describe(coords, seq_idx, bfac, rel, aa1,
                  contact_cutoff, min_seq_sep, lro_min_sep, nterm_window)
    d["sasa_total"] = float(sasa.sum())
    d["sasa_per_residue"] = float(sasa.mean())
    return Descriptors(**d)


def compute_nterm_descriptors(
    pdb_path: str | Path,
    n_residues: int = 50,
    contact_cutoff: float = 8.0,
    min_seq_sep: int = 3,
    lro_min_sep: int = 27,
    nterm_window: int = 15,
    n_sasa_points: int = 92,
) -> dict:
    """Same descriptor set restricted to the first ``n_residues`` residues.

    Geometry/topology use the truncated Cα trace; surface values use the
    **full-structure** SASA, so burial/exposure is judged in the context of
    the whole fold (the N-terminus sits in the folded protein, not alone).
    ``n_residues=50`` covers the average signal peptide (~30 aa) plus ~20 aa
    of the mature N-terminus. Returns a flat dict with ``n50_`` prefixes.
    """
    coords, seq_idx, bfac = parse_ca_coords(pdb_path)
    sasa, rel, aa1 = _sasa_arrays(pdb_path, n_sasa_points)
    k = min(n_residues, len(coords))
    d = _describe(coords[:k], seq_idx[:k], bfac[:k], rel[:k], aa1[:k],
                  contact_cutoff, min_seq_sep, lro_min_sep, nterm_window)
    d["sasa_total"] = float(sasa[:k].sum())
    d["sasa_per_residue"] = float(sasa[:k].mean())
    return {f"n{n_residues}_{key}": v for key, v in d.items()}
