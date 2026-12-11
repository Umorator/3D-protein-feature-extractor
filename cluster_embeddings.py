"""Cluster ESM-IF1 structure embeddings and compare with hand-crafted descriptors.

Usage: python cluster_embeddings.py [results_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_localization import CLASSES, COLORS, kmeans_pp, reduce_dims, silhouette_score

RESULTS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results_survey"
EMB_DIR = RESULTS_DIR / "embeddings"


def main() -> None:
    from secretome3d.annotations import parse_annotations

    frames = []
    for csv_path in sorted(RESULTS_DIR.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        df = df[df["status"] == "ok"].dropna(subset=["mean_plddt"])
        organism = csv_path.stem.replace("survey_", "")
        df["organism"] = organism
        labels = parse_annotations(
            str(Path(__file__).parent / "data" / f"{organism}_annotations.tsv")
        )
        df["true_class"] = df["accession"].map(labels)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["true_class"])

    # Load embeddings
    embs, keep = [], []
    for _, row in df.iterrows():
        path = EMB_DIR / f"{row['accession']}.npy"
        if path.exists():
            embs.append(np.load(path))
            keep.append(True)
        else:
            keep.append(False)
    df = df[keep].reset_index(drop=True)
    X = np.stack(embs)
    print(f"Proteins with embeddings + annotations: {len(df)}")
    print(df.groupby(["organism", "true_class"]).size().unstack(fill_value=0))

    # Standardize embedding dims, PCA + k-means
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    scores, evr = reduce_dims(X, method="umap")
    df[["D1", "D2"]] = scores
    rng = np.random.default_rng(42)
    df["cluster"] = kmeans_pp(Xs, k=3, rng=rng)
    sil = silhouette_score(Xs, df["cluster"].to_numpy())
    print(f"Silhouette (ESM-IF1 embeddings, k=3): {sil:.3f}")
    print(pd.crosstab(df["cluster"], df["true_class"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for cls in CLASSES:
        m = df["true_class"] == cls
        axes[0].scatter(df.loc[m, "D1"], df.loc[m, "D2"], s=8, alpha=0.5,
                        c=COLORS[cls], label=cls)
    axes[0].legend(markerscale=2)
    axes[0].set_title("True localization class")
    palette = plt.get_cmap("tab10").colors
    for c in sorted(df["cluster"].unique()):
        m = df["cluster"] == c
        axes[1].scatter(df.loc[m, "D1"], df.loc[m, "D2"], s=8, alpha=0.5,
                        color=palette[c], label=f"cluster {c}")
    axes[1].legend(markerscale=2)
    axes[1].set_title(f"k-means clusters (k=3, silhouette={sil:.2f})")
    for ax in axes:
        ax.set_xlabel("UMAP-1" if evr is None else f"PC1 ({evr[0]*100:.0f}% var)")
        ax.set_ylabel("UMAP-2" if evr is None else f"PC2 ({evr[1]*100:.0f}% var)")
    fig.suptitle("UMAP of ESM-IF1 structure embeddings (UniProt-annotated subset)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "clustering_embeddings_pca.png", dpi=150)
    print(f"Figure saved to {RESULTS_DIR / 'clustering_embeddings_pca.png'}")


if __name__ == "__main__":
    main()
