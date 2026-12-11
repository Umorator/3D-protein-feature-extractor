"""Rotating 3D protein GIF for the README.

Renders the C-alpha trace of a structure as a 3D ribbon, colored by per-
residue relative solvent accessibility (surface vs buried), and rotates it
360 degrees. Saved as an animated GIF via Pillow.

Usage: python make_rotation_gif.py [pdb_path] [out_gif]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from secretome3d.sasa import parse_atoms, residue_sasa, shrake_rupley
from secretome3d.descriptors import parse_ca_coords

BASE = Path(__file__).parent
DEFAULT_PDB = BASE / "results_survey" / "structures" / "P54423.pdb"  # WprA, secreted
DEFAULT_OUT = BASE / "results_survey" / "protein_rotation.gif"


def main(pdb_path: str = str(DEFAULT_PDB), out_gif: str = str(DEFAULT_OUT)) -> None:
    coords, _, _ = parse_ca_coords(pdb_path)
    atoms = parse_atoms(pdb_path)
    res = residue_sasa(atoms, shrake_rupley(atoms, n_points=46))
    rel = res["rel_sasa"]

    # Center and scale coordinates
    coords = coords - coords.mean(axis=0)
    lim = np.abs(coords).max() * 1.1

    fig = plt.figure(figsize=(5, 4), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)

    # Color trace segments by per-residue rel. ASA (surface=yellow, buried=purple)
    points = ax.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=rel, cmap="viridis", vmin=0, vmax=1, s=8, depthshade=False,
    )
    ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="gray", lw=0.6, alpha=0.6)
    cbar = fig.colorbar(points, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("relative ASA", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    def rotate(frame: int) -> None:
        ax.view_init(elev=20, azim=frame * 360 / N_FRAMES)

    N_FRAMES = 36
    anim = FuncAnimation(fig, rotate, frames=N_FRAMES, interval=120)
    anim.save(out_gif, writer=PillowWriter(fps=9))
    plt.close(fig)
    print(f"Saved {out_gif}")


if __name__ == "__main__":
    pdb = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_PDB)
    out = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT_OUT)
    main(pdb, out)
