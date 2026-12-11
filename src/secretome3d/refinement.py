"""Structure refinement: AMBER14 energy minimization with OpenMM.

Predicted structures (AlphaFold/ESM) are geometrically accurate at the fold
level but not stereochemically clean: pLDDT measures placement confidence,
not bond geometry. Refinement relieves steric clashes and strained local
geometry without changing the fold — the same Amber relaxation step that
ends the AlphaFold pipeline itself.

Validation proxies (pure numpy, no external tools):
* clash count — heavy-atom pairs overlapping > 0.4 Å vs summed vdW radii
  (MolProbity-style), excluding same/adjacent residues
* Ramachandran favored fraction — phi/psi dihedrals from backbone atoms,
  counted in approximate favored regions (alpha + beta basins)
* potential energy before/after minimization
* descriptor drift — confirms the fold did not move (Rg, RCO, SASA)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .sasa import VDW_RADII, parse_atoms

_CLASH_OVERLAP = 0.4  # Å beyond summed vdW radii that counts as a clash

_BACKBONE = {"N", "CA", "C"}


def parse_backbone(pdb_path: str | Path) -> dict:
    """Parse N, CA, C atoms per residue for dihedral computation."""
    coords: dict[int, dict[str, np.ndarray]] = {}
    with open(pdb_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in _BACKBONE:
                continue
            resseq = int(line[22:26])
            coords.setdefault(resseq, {})[atom] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return {r: a for r, a in coords.items() if set(a) == _BACKBONE}


def _dihedral(p0, p1, p2, p3) -> float:
    """Dihedral angle in degrees for four points."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def ramachandran(pdb_path: str | Path) -> np.ndarray:
    """(phi, psi) pairs in degrees for each residue with complete backbone."""
    bb = parse_backbone(pdb_path)
    seqs = sorted(bb)
    pairs = []
    for i, r in enumerate(seqs):
        phi = psi = np.nan
        if i > 0 and seqs[i - 1] in bb:
            prev_c = bb[seqs[i - 1]]["C"]
            phi = _dihedral(prev_c, bb[r]["N"], bb[r]["CA"], bb[r]["C"])
        if i < len(seqs) - 1 and seqs[i + 1] in bb:
            next_n = bb[seqs[i + 1]]["N"]
            psi = _dihedral(bb[r]["N"], bb[r]["CA"], bb[r]["C"], next_n)
        pairs.append((phi, psi))
    return np.array(pairs)


def favored_fraction(pdb_path: str | Path) -> float:
    """Fraction of residues in approximate favored Ramachandran regions.

    Alpha basin: phi in [-160, -20], psi in [-120, 30].
    Beta basin: phi in [-220, -60], psi in [60, 240] (modulo ±180 wrap).
    """
    pairs = ramachandran(pdb_path)
    ok = pairs[~np.isnan(pairs).any(axis=1)]
    if len(ok) == 0:
        return float("nan")
    phi, psi = ok[:, 0], ok[:, 1]
    alpha = (-160 < phi) & (phi < -20) & (-120 < psi) & (psi < 30)
    beta = (-180 < phi) & (phi < -60) & ((60 < psi) | (psi < -150))
    return float((alpha | beta).mean())


def clash_count(pdb_path: str | Path) -> int:
    """Heavy-atom clashes: pairs overlapping more than 0.4 Å (vdW radii).

    Hydrogens are ignored so raw (H-free) and refined (H-added) models are
    comparable. Excludes pairs in the same or adjacent residues.
    """
    atoms = parse_atoms(pdb_path)
    heavy = atoms.elements != "H"
    coords = atoms.coords[heavy]
    radii = np.array(
        [VDW_RADII.get(e, 1.70) for e in atoms.elements[heavy]]
    )
    resseq = atoms.resseqs[heavy]
    clashes = 0
    for i in range(len(coords)):
        d = np.linalg.norm(coords[i + 1:] - coords[i], axis=1)
        res_gap = np.abs(resseq[i + 1:] - resseq[i])
        limit = radii[i] + radii[i + 1:] - _CLASH_OVERLAP
        clashes += int(np.count_nonzero((d < limit) & (res_gap > 1)))
    return clashes


def refine_pdb(
    pdb_in: str | Path,
    pdb_out: str | Path,
    max_iterations: int = 1000,
    tolerance_kj: float = 10.0,
) -> dict:
    """Energy-minimize a PDB with AMBER14 (heavy-atom restraint-free).

    Returns validation stats before/after: potential energy, clash count,
    favored Ramachandran fraction, and Cα RMSD of the relaxation.
    """
    from openmm import LangevinMiddleIntegrator, unit  # noqa: PLC0415
    from openmm.app import (  # noqa: PLC0415
        ForceField,
        Modeller,
        PDBFile,
        Simulation,
    )

    pdb = PDBFile(str(pdb_in))
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens()

    ff = ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    system = ff.createSystem(modeller.topology)
    integrator = LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond
    )
    sim = Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)

    stats: dict = {}
    stats["energy_before_kj"] = float(
        sim.context.getState(getEnergy=True).getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )
    sim.minimizeEnergy(tolerance=tolerance_kj, maxIterations=max_iterations)
    state = sim.context.getState(getEnergy=True, getPositions=True)
    stats["energy_after_kj"] = float(
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    )

    refined = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    stats["ca_rmsd_a"] = _ca_rmsd(modeller.positions, refined, modeller.topology)

    PDBFile.writeFile(sim.topology, state.getPositions(), open(pdb_out, "w"))

    stats["clashes_before"] = clash_count(pdb_in)
    stats["clashes_after"] = clash_count(pdb_out)
    stats["rama_favored_before"] = favored_fraction(pdb_in)
    stats["rama_favored_after"] = favored_fraction(pdb_out)
    return stats


def _ca_rmsd(pos_a, pos_b, topology) -> float:
    """RMSD (Å) over CA atoms between two position sets (same topology)."""
    from openmm import unit  # noqa: PLC0415

    ca_idx = [a.index for a in topology.atoms() if a.name == "CA"]
    if hasattr(pos_a, "value_in_unit"):
        pos_a = pos_a.value_in_unit(unit.angstrom)
    a = np.asarray(pos_a, dtype=float)[ca_idx]
    b = np.asarray(pos_b, dtype=float)[ca_idx]
    diff = a - b
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))
