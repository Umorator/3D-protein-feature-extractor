"""Unit tests for RCC extraction on synthetic coordinates."""

import numpy as np

from secretome3d.rcc import (
    RCC_CLASSES,
    build_contact_graph,
    classify_clique,
    compute_rcc,
    enumerate_maximal_cliques,
)


def _triangle_coords():
    """Three points all within 8 A of each other."""
    return np.array([[0, 0, 0], [3.8, 0, 0], [1.9, 3.3, 0]], dtype=float)


def test_class_3_consecutive_triangle():
    # Residues 1,2,3 mutually contacting -> one clique of class [3]
    coords = _triangle_coords()
    seq = np.array([1, 2, 3])
    res = compute_rcc(coords, seq, normalize=False)
    idx = RCC_CLASSES.index((3,))
    assert res.vector[idx] == 1
    assert res.n_cliques == 1


def test_class_111_non_adjacent_triangle():
    # Residues 1,5,10 mutually contacting -> one clique of class [1,1,1]
    coords = _triangle_coords()
    seq = np.array([1, 5, 10])
    res = compute_rcc(coords, seq, normalize=False)
    assert res.vector[RCC_CLASSES.index((1, 1, 1))] == 1
    assert res.vector[RCC_CLASSES.index((3,))] == 0


def test_maximality_tetrahedron():
    # Four residues forming a tetrahedron (all pairwise contacts): the only
    # maximal clique is size 4 -> class [4]; the size-3 triangles are NOT
    # maximal and must not be counted.
    coords = np.array(
        [[0, 0, 0], [3.8, 0, 0], [1.9, 3.3, 0], [1.9, 1.1, 3.0]], dtype=float
    )
    seq = np.array([1, 2, 3, 4])
    res = compute_rcc(coords, seq, normalize=False)
    assert res.vector[RCC_CLASSES.index((4,))] == 1
    assert res.n_cliques == 1  # no size-3 leftovers


def test_class_22_two_pairs():
    # Residues 45,46 and 101,102 all mutually contacting -> class [2,2]
    coords = np.array(
        [[0, 0, 0], [3.8, 0, 0], [1.9, 3.3, 0], [1.9, 1.1, 3.0]], dtype=float
    )
    seq = np.array([45, 46, 101, 102])
    res = compute_rcc(coords, seq, normalize=False)
    assert res.vector[RCC_CLASSES.index((2, 2))] == 1


def test_normalize_sums_to_one():
    coords = _triangle_coords()
    seq = np.array([1, 2, 3])
    res = compute_rcc(coords, seq, normalize=True)
    assert np.isclose(res.vector.sum(), 1.0)


def test_no_cliques_returns_zeros():
    # Two residues 30 A apart: no contacts, no cliques
    coords = np.array([[0, 0, 0], [30, 0, 0]], dtype=float)
    seq = np.array([1, 2])
    res = compute_rcc(coords, seq, normalize=True)
    assert res.n_cliques == 0
    assert res.vector.sum() == 0.0


def test_enumerate_maximal_cliques_finds_all():
    # Graph: square {0,1,2,3} fully connected plus isolated 4
    coords = np.array(
        [[0, 0, 0], [3.8, 0, 0], [1.9, 3.3, 0], [1.9, 1.1, 3.0], [50, 0, 0]],
        dtype=float,
    )
    adj = build_contact_graph(coords, cutoff=8.0)
    cliques = enumerate_maximal_cliques(adj)
    assert len(cliques) == 2  # the tetrahedron and the singleton {4}
    assert (0, 1, 2, 3) in cliques and (4,) in cliques


def test_classify_clique_runs():
    seq = np.array([45, 46, 101, 102])
    assert classify_clique((0, 1, 2, 3), seq) == (2, 2)
    seq2 = np.array([1, 2, 3, 9])
    assert classify_clique((0, 1, 2, 3), seq2) == (1, 3)
