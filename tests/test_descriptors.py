"""Unit tests for descriptor math on synthetic coordinates."""

import numpy as np
import pytest

from secretome3d.descriptors import (
    contact_pairs,
    compute_descriptors,
    parse_ca_coords,
    radius_of_gyration,
)
from secretome3d.secretion import classify_signal_peptide
from secretome3d.proteome import ProteinRecord, parse_fasta


def _write_pdb(tmp_path, coords, seq_ids, bfacs=None):
    """Write a minimal CA-only PDB file."""
    bfacs = bfacs or [0.0] * len(coords)
    pdb = tmp_path / "test.pdb"
    with open(pdb, "w") as fh:
        for i, ((x, y, z), s, b) in enumerate(zip(coords, seq_ids, bfacs)):
            fh.write(
                "ATOM  {num:>5}  CA  ALA A{res:>4}    "
                "{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}\n".format(
                    num=i + 1, res=s, x=x, y=y, z=z, occ=1.00, b=b
                )
            )
    return str(pdb)


def test_parse_ca_coords(tmp_path):
    coords = [(0, 0, 0), (3.8, 0, 0), (7.6, 0, 0)]
    seq = [1, 2, 3]
    bfacs = [90.0, 80.0, 70.0]
    path = _write_pdb(tmp_path, coords, seq, bfacs)
    c, s, b = parse_ca_coords(path)
    assert len(c) == 3
    assert np.allclose(s, seq)
    assert np.isclose(b.mean(), 80.0)


def test_radius_of_gyration_line():
    # 3 points equally spaced on x-axis: centroid at middle, Rg = 3.8*sqrt(2/3)
    coords = np.array([[0, 0, 0], [3.8, 0, 0], [7.6, 0, 0]], dtype=float)
    rg = radius_of_gyration(coords)
    assert np.isclose(rg, 3.8 * np.sqrt(2.0 / 3.0), rtol=1e-3)


def test_contact_pairs_basic():
    coords = np.array(
        [[0, 0, 0], [3.8, 0, 0], [20, 0, 0], [23.8, 0, 0]], dtype=float
    )
    seq = np.array([1, 2, 3, 4])
    pairs = contact_pairs(coords, seq, cutoff=8.0, min_seq_sep=3)
    # only pair (1,4) has |i-j| >= 3 and dist 23.8? -> dist 23.8 > 8 -> none
    assert len(pairs) == 0
    pairs = contact_pairs(coords, seq, cutoff=8.0, min_seq_sep=1)
    assert len(pairs) == 2  # (1,2) and (3,4)


def test_compute_descriptors_end_to_end(tmp_path):
    # Small synthetic fold: two clusters far apart -> some contacts
    coords = [(0, 0, 0), (3.8, 0, 0), (7.6, 0, 0), (0, 30, 0), (3.8, 30, 0)]
    seq = list(range(1, 6))
    bfacs = [95.0] * 5
    path = _write_pdb(tmp_path, coords, seq, bfacs)
    d = compute_descriptors(path)
    assert d.n_residues == 5
    assert np.isclose(d.mean_plddt, 95.0)
    assert d.radius_of_gyration > 0
    assert d.compactness > 0


def test_compute_nterm_descriptors_prefix_and_cap(tmp_path):
    # 60-residue chain: n50_* features describe only the first 50
    import math

    coords = [(10.0 * math.cos(i), 10.0 * math.sin(i), 2.0 * i)
              for i in range(60)]
    seq = list(range(1, 61))
    path = _write_pdb(tmp_path, coords, seq, [90.0] * 60)
    from secretome3d.descriptors import compute_nterm_descriptors

    d = compute_descriptors(path)
    n = compute_nterm_descriptors(path)
    assert n["n50_n_residues"] == 50
    assert len(n) == len(d.as_dict())
    assert all(k.startswith("n50_") for k in n)
    assert 0 < n["n50_sasa_total"] < d.sasa_total


def test_compute_nterm_descriptors_short_protein(tmp_path):
    # Protein shorter than 50 aa: subset falls back to the whole chain
    coords = [(0, 0, 0), (3.8, 0, 0), (7.6, 0, 0), (0, 30, 0), (3.8, 30, 0)]
    seq = list(range(1, 6))
    path = _write_pdb(tmp_path, coords, seq)
    from secretome3d.descriptors import compute_nterm_descriptors

    n = compute_nterm_descriptors(path)
    assert n["n50_n_residues"] == 5
    d = compute_descriptors(path)
    assert np.isclose(n["n50_radius_of_gyration"], d.radius_of_gyration)


def test_signal_peptide_classification():
    # Classic Sec SP: N-positive + long hydrophobic run + small residues after
    seq = "MKKLVAVAILAAVGLLAGTATA" + "D" * 50
    rec = ProteinRecord("X", "P00001", seq)
    hit = classify_signal_peptide(rec)
    assert hit.sp_type == "Sec"
    assert hit.n_positive_count >= 1
    # No SP: globular hydrophilic N-terminus
    rec2 = ProteinRecord("Y", "P00002", "MEKQDTGSVPA" + "E" * 50)
    hit2 = classify_signal_peptide(rec2)
    assert hit2.sp_type == "none"
    # Tat: twin-arginine motif with hydrophobic region
    seq3 = "MRRFILAAAVVVLGSAA" + "D" * 50
    rec3 = ProteinRecord("Z", "P00003", seq3)
    hit3 = classify_signal_peptide(rec3)
    assert hit3.sp_type == "Tat"


def test_fasta_parsing(tmp_path):
    f = tmp_path / "prot.fasta"
    f.write_text(
        ">sp|P62807|APRE_BACSU Subtilisin E OS=Bacillus subtilis\n"
        "MRSKKWISLLLL\n"
        ">tr|Q9XYZ9|FOO_BACLI something else\n"
        "MEPEPEPEP\n"
    )
    recs = parse_fasta(str(f))
    assert len(recs) == 2
    assert recs[0].accession == "P62807"
    assert recs[0].record_id == "APRE_BACSU"
    assert recs[1].accession == "Q9XYZ9"
    assert recs[0].length == 12


def test_shrake_rupley_isolated_atom():
    from secretome3d.sasa import AtomTable, shrake_rupley, VDW_RADII, PROBE_RADIUS
    # A single isolated atom: full sphere accessible
    atoms = AtomTable(
        np.array([[0.0, 0.0, 0.0]]), np.array(["C"]),
        np.array(["ALA"]), np.array([1]),
    )
    sasa = shrake_rupley(atoms, n_points=92)
    r = VDW_RADII["C"] + PROBE_RADIUS
    assert np.isclose(sasa[0], 4 * np.pi * r * r, rtol=0.05)


def test_shrake_rupley_buried_atom():
    from secretome3d.sasa import AtomTable, shrake_rupley
    # Atom at center of a dense shell of atoms -> mostly buried
    shell = []
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        for phi in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            shell.append([2.0 * np.sin(theta) * np.cos(phi),
                          2.0 * np.sin(theta) * np.sin(phi),
                          2.0 * np.cos(theta)])
    coords = np.array([[0.0, 0.0, 0.0]] + shell)
    atoms = AtomTable(
        coords, np.array(["C"] * len(coords)),
        np.array(["ALA"] * len(coords)), np.arange(1, len(coords) + 1),
    )
    sasa = shrake_rupley(atoms, n_points=92)
    assert sasa[0] < 0.2 * 4 * np.pi * (1.7 + 1.4) ** 2
    assert sasa[1:].mean() > sasa[0]  # shell atoms are more exposed


def test_surface_descriptors(tmp_path):
    # End-to-end: extended descriptors exist and are bounded
    coords = [(i * 3.8, 0, 0) for i in range(10)]
    seq = list(range(1, 11))
    bfacs = [90.0] * 10
    path = _write_pdb(tmp_path, coords, seq, bfacs)
    d = compute_descriptors(path)
    assert 0.0 <= d.surface_hydrophobic_frac <= 1.0
    assert 0.0 <= d.buried_hydrophobic_frac <= 1.0
    assert d.sasa_total > 0
    assert d.shape_anisotropy >= -1e-9  # 0 = sphere, 1 = rod
    assert d.contact_density >= 0
