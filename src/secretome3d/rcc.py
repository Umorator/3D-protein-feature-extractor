"""Residue Cluster Classes (RCCs) — 26 structural motifs from contact graphs.

RCCs were introduced by Smole et al. (Entropy 2020, 22(4):472,
https://www.mdpi.com/1099-4300/22/4/472) as descriptors of local structural
organization. The workflow:

1. Build a residue contact graph (C-alpha distances <= ``cutoff``,
   8 Angstrom by default). The paper's best-performing graph used 7–8 A
   without side-chain atoms; we use the CA trace as a pure-backbone
   approximation.
2. Enumerate all *maximal* cliques of sizes 3–6 with the Tomita algorithm
   (Bron–Kerbosch with pivoting). A clique that can be extended by another
   residue is not maximal and is discarded.
3. Classify each clique by the pattern of sequence-adjacent runs among its
   residues, sorted by sequence position. For example, a clique made of
   residues 45–46 and 101–102 consists of two runs of length 2, giving the
   class [2,2]; three consecutive residues in contact give class [3].

There are exactly 26 classes (the integer partitions of 3, 4, 5 and 6):
3 classes of size 3, 5 of size 4, 7 of size 5 and 11 of size 6.

The RCC vector per protein is the 26 counts, optionally normalized to
frequencies (sum = 1) so proteins of different size are comparable.

Reference implementation (paper authors): https://github.com/C3-Consensus/RCC
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .descriptors import parse_ca_coords

# Canonical RCC classes, sorted run-length tuples, ordered by (size, pattern).
RCC_CLASSES: tuple[tuple[int, ...], ...] = (
    # size 3
    (1, 1, 1), (1, 2), (3,),
    # size 4
    (1, 1, 1, 1), (1, 1, 2), (2, 2), (1, 3), (4,),
    # size 5
    (1, 1, 1, 1, 1), (1, 1, 1, 2), (1, 1, 3), (1, 4), (1, 2, 2), (2, 3), (5,),
    # size 6
    (1, 1, 1, 1, 1, 1), (1, 1, 1, 1, 2), (1, 1, 1, 3), (1, 1, 2, 2),
    (1, 1, 4), (1, 2, 3), (1, 5), (2, 2, 2), (2, 4), (3, 3), (6,),
)

# Human-readable feature names, e.g. "rcc_1_1_1" ... "rcc_6".
RCC_NAMES: list[str] = ["rcc_" + "_".join(map(str, c)) for c in RCC_CLASSES]


def build_contact_graph(
    coords: np.ndarray, cutoff: float = 8.0
) -> list[set[int]]:
    """Adjacency list for the CA contact graph.

    Unlike the descriptor contact map, sequence-adjacent residues (|i-j| = 1)
    *are* edges here — classes like [3] require them. Only spatial distance
    decides; no sequence-separation filter.
    """
    n = len(coords)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        d = np.linalg.norm(coords[i + 1:] - coords[i], axis=1)
        for off in np.nonzero(d <= cutoff)[0]:
            j = i + 1 + int(off)
            adj[i].add(j)
            adj[j].add(i)
    return adj


def enumerate_maximal_cliques(adj: list[set[int]]) -> list[tuple[int, ...]]:
    """All maximal cliques via Bron–Kerbosch with pivoting (Tomita).

    Contact graphs of globular proteins are sparse and low-clique-size, so
    plain Tomita is fast enough (typically milliseconds per protein).
    """
    cliques: list[tuple[int, ...]] = []
    adj = [set(a) for a in adj]  # avoid mutating the caller's lists

    def bk(r: set[int], p: set[int], x: set[int]) -> None:
        if not p and not x:
            cliques.append(tuple(sorted(r)))
            return
        union = p | x
        pivot = max(union, key=lambda v: len(adj[v] & p)) if union else None
        candidates = p - adj[pivot] if pivot is not None else set(p)
        for v in list(candidates):
            bk(r | {v}, p & adj[v], x & adj[v])
            p.discard(v)
            x.add(v)

    bk(set(), set(range(len(adj))), set())
    return cliques


def classify_clique(clique: tuple[int, ...], seq_idx: np.ndarray) -> tuple[int, ...]:
    """RCC class of a clique: sorted run lengths of sequence-adjacent runs."""
    idx = sorted(int(seq_idx[v]) for v in clique)
    runs = []
    current = 1
    for a, b in zip(idx, idx[1:]):
        if b - a == 1:
            current += 1
        else:
            runs.append(current)
            current = 1
    runs.append(current)
    return tuple(sorted(runs))


@dataclass
class RCCResult:
    vector: np.ndarray          # 26 counts or frequencies, ordered as RCC_CLASSES
    n_cliques: int              # total cliques of sizes 3-6
    clique_classes: list[tuple[int, ...]]  # raw classes (for debugging)


def compute_rcc(
    coords: np.ndarray,
    seq_idx: np.ndarray,
    cutoff: float = 8.0,
    min_size: int = 3,
    max_size: int = 6,
    normalize: bool = True,
) -> RCCResult:
    """Compute the 26-dim RCC vector from CA coordinates."""
    adj = build_contact_graph(coords, cutoff)
    classes = []
    for clique in enumerate_maximal_cliques(adj):
        if min_size <= len(clique) <= max_size:
            classes.append(classify_clique(clique, seq_idx))

    vector = np.zeros(len(RCC_CLASSES), dtype=float)
    for cls in classes:
        vector[RCC_CLASSES.index(cls)] += 1.0
    if normalize and vector.sum() > 0:
        vector /= vector.sum()
    return RCCResult(vector=vector, n_cliques=len(classes), clique_classes=classes)


def compute_rcc_from_pdb(
    pdb_path: str | Path,
    cutoff: float = 8.0,
    normalize: bool = True,
) -> RCCResult:
    """Compute the RCC vector for one PDB file."""
    coords, seq_idx, _ = parse_ca_coords(pdb_path)
    return compute_rcc(coords, seq_idx, cutoff=cutoff, normalize=normalize)
