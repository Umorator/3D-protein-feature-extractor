"""Structure embeddings from ESM-IF1 (inverse folding) encoder.

ESM-IF1 (esm_if1_gvp4_t16_142M_UR50) is a GVP-GNN trained for inverse
folding: its encoder maps backbone geometry (N, CA, C coordinates) to
512-dimensional per-residue representations conditioned on 3D structure.
We mean-pool per-residue encoder outputs into a fixed-size structure
embedding per protein.

GearNet (via torchdrug) would be the alternative GNN encoder; ESM-IF1 is
preferred here because it ships in `fair-esm` with only PyTorch as a
dependency.

Requires: torch, fair-esm (optional dependencies — this module is imported
lazily by the embedding script, not by the core package).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _install_torch_scatter_shim() -> None:
    """Shim torch_scatter with torch_geometric's pure-PyTorch scatter.

    fair-esm's GVP modules import torch_scatter directly, but torch_scatter
    needs a version-matched compiled wheel that often doesn't exist for
    recent torch versions. torch_geometric.utils.scatter is a pure-torch
    drop-in with the same semantics.
    """
    import importlib.util
    import sys
    import types

    if importlib.util.find_spec("torch_scatter") is not None:
        return
    from torch_geometric.utils import scatter as _tg_scatter  # noqa: PLC0415

    mod = types.ModuleType("torch_scatter")

    def scatter_add(src, index, dim=-2, out=None, dim_size=None):
        return _tg_scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="sum")

    def scatter(src, index, dim=-2, out=None, dim_size=None, reduce="sum"):
        reduce = {"add": "sum"}.get(reduce, reduce)
        return _tg_scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce=reduce)

    mod.scatter_add = scatter_add
    mod.scatter = scatter
    sys.modules["torch_scatter"] = mod


def load_model(device: str = "cpu"):
    _install_torch_scatter_shim()
    import esm  # noqa: PLC0415  (lazy import: heavy optional dependency)

    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.eval().to(device)
    return model, alphabet


def embed_pdb(model, pdb_path: str | Path, device: str = "cpu") -> np.ndarray:
    """Return the mean-pooled 512-dim ESM-IF1 structure embedding."""
    import biotite.structure.io.pdb as biotite_pdb  # noqa: PLC0415
    import esm  # noqa: PLC0415
    import torch  # noqa: PLC0415

    structure = biotite_pdb.PDBFile.read(str(pdb_path)).get_structure(model=1)
    coords, _ = esm.inverse_folding.util.extract_coords_from_structure(structure)

    coords_t = torch.from_numpy(coords).float()[None].to(device)
    confidence = torch.ones(coords_t.shape[:2], device=device)  # (B, L)
    padding_mask = torch.zeros(coords_t.shape[:2], dtype=torch.bool, device=device)

    with torch.no_grad():
        encoder_out = model.encoder(coords_t, padding_mask, confidence)
    # encoder_out["encoder_out"][0]: (L, B, C) -> per-residue reps
    reps = encoder_out["encoder_out"][0][:, 0, :]  # (L, 512)
    return reps.mean(dim=0).cpu().numpy()


def embed_pdb_all_layers(
    model, pdb_path: str | Path, device: str = "cpu"
) -> np.ndarray:
    """Mean-pooled 512-d embedding per encoder hidden state.

    Returns an array of shape (n_states, 512): state 0 is the pre-layer
    embedding (GVP features after the input projection), states 1..N are the
    outputs of each encoder layer, and the last state equals the final-layer
    embedding returned by :func:`embed_pdb`. Intermediate layers sometimes
    carry more task-relevant signal than the final one (cf. layer-wise
    analyses in protein LMs, e.g. ESM-2 layer 24 outperforming the final
    layer for signal-peptide prediction in SPrank).
    """
    import biotite.structure.io.pdb as biotite_pdb  # noqa: PLC0415
    import esm  # noqa: PLC0415
    import torch  # noqa: PLC0415

    structure = biotite_pdb.PDBFile.read(str(pdb_path)).get_structure(model=1)
    coords, _ = esm.inverse_folding.util.extract_coords_from_structure(structure)

    coords_t = torch.from_numpy(coords).float()[None].to(device)
    confidence = torch.ones(coords_t.shape[:2], device=device)
    padding_mask = torch.zeros(coords_t.shape[:2], dtype=torch.bool, device=device)

    with torch.no_grad():
        encoder_out = model.encoder(
            coords_t, padding_mask, confidence, return_all_hiddens=True
        )
    states = encoder_out["encoder_states"]  # list of (L, B, 512)
    return np.stack([s[:, 0, :].mean(dim=0).cpu().numpy() for s in states])


def embed_directory(
    struct_dir: str | Path,
    out_dir: str | Path,
    device: str = "cpu",
    limit: int | None = None,
) -> list[Path]:
    """Embed every cached PDB in a directory; save one .npy per accession."""
    struct_dir, out_dir = Path(struct_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdbs = sorted(struct_dir.glob("*.pdb"))
    if limit is not None:
        pdbs = pdbs[:limit]
    todo = [p for p in pdbs if not (out_dir / f"{p.stem}.npy").exists()]
    print(f"{len(pdbs)} structures, {len(todo)} to embed")
    if not todo:
        return []

    model, _ = load_model(device)
    written = []
    for i, pdb in enumerate(todo, 1):
        try:
            emb = embed_pdb(model, pdb, device)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {pdb.stem}: {exc}")
            continue
        out = out_dir / f"{pdb.stem}.npy"
        np.save(out, emb)
        written.append(out)
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} embedded")
    return written
