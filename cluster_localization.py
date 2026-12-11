"""Cluster localization classes in descriptor space.

Loads the survey CSVs, standardizes descriptors, runs PCA (numpy SVD) and
k-means (numpy, k-means++ init), computes a silhouette score, and produces:

* ``clustering_pca.png``     — PCA colored by true class and by cluster
* ``class_distributions.png``— per-class violin plots of all descriptors

Usage: python cluster_localization.py [results_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results_survey"
DATA_DIR = Path(__file__).parent / "data"

DESCRIPTORS = [
    ("mean_plddt", "Mean pLDDT"),
    ("relative_contact_order", "Relative contact order"),
    ("absolute_contact_order", "Absolute contact order"),
    ("long_range_order", "Long-range order"),
    ("radius_of_gyration", "Radius of gyration (Å)"),
    ("compactness", "Compactness (Rg / L^1/3)"),
    ("nterm_exposure", "N-terminus exposure"),
    ("sasa_per_residue", "SASA per residue (Å²)"),
    ("surface_hydrophobic_frac", "Surface hydrophobic fraction"),
    ("surface_charged_frac", "Surface charged fraction"),
    ("buried_hydrophobic_frac", "Buried hydrophobic fraction"),
    ("largest_hydrophobic_patch_frac", "Largest hydrophobic patch (frac.)"),
    ("nterm_sasa", "N-terminus relative ASA"),
    ("surface_roughness", "Surface roughness"),
    ("asphericity", "Asphericity"),
    ("shape_anisotropy", "Shape anisotropy"),
    ("contact_density", "Contact density"),
    ("dipole_moment", "Charge dipole / Rg"),
]
CLASSES = ["secreted", "membrane", "cytoplasmic"]
COLORS = {"secreted": "#4C9BE0", "membrane": "#E0744C", "cytoplasmic": "#8CB369"}


def kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 20, n_iter: int = 200):
    """k-means with k-means++ initialization and multiple restarts."""
    best_inertia, best_labels = np.inf, None
    for _ in range(n_init):
        # k-means++ seeding
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        centers = np.array(centers)
        for _ in range(n_iter):
            dist = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
            labels = dist.argmin(axis=1)
            new = np.array([
                X[labels == c].mean(axis=0) if (labels == c).any() else centers[c]
                for c in range(k)
            ])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = ((X - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels
    return best_labels


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (pairwise distances)."""
    D = np.sqrt(((X[:, None, :] - X[None]) ** 2).sum(-1))
    s = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(s))


def pca(X: np.ndarray, n_components: int = 2):
    """PCA via SVD on standardized input; returns (scores, explained_variance_ratio)."""
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    var = S ** 2 / (len(Xs) - 1)
    return U[:, :n_components] * S[:n_components], var / var.sum()


def reduce_dims(X: np.ndarray, n_components: int = 2, method: str = "umap"):
    """Dimensionality reduction for visualization: UMAP (default) or PCA.

    UMAP is the de-facto standard in modern ML workflows; it preserves
    non-linear structure that PCA misses. Returns (scores, ratios) where
    ratios is None for UMAP (no variance-explained semantics).
    """
    if method == "umap":
        try:
            import umap  # noqa: PLC0415
        except ImportError:
            return pca(X, n_components)
        Xs = (X - X.mean(axis=0)) / X.std(axis=0)
        reducer = umap.UMAP(n_components=n_components, random_state=42)
        scores = reducer.fit_transform(Xs)
        return scores, None
    return pca(X, n_components)


def main() -> None:
    from secretome3d.annotations import parse_annotations

    frames = []
    for csv_path in sorted(RESULTS_DIR.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        df = df[df["status"] == "ok"].dropna(subset=["mean_plddt"])
        organism = csv_path.stem.replace("survey_", "")
        df["organism"] = organism
        tsv = DATA_DIR / f"{organism}_annotations.tsv"
        if tsv.exists():
            labels = parse_annotations(str(tsv))
            df["annotated_localization"] = df["accession"].map(labels)
        else:
            df["annotated_localization"] = None
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(f"Total proteins with descriptors: {len(df)}")

    # Benchmark heuristic vs curated annotation (annotated subset only)
    bench = df.dropna(subset=["annotated_localization"])
    agree = (bench["localization"] == bench["annotated_localization"]).mean()
    print(f"\nAnnotated subset: {len(bench)} proteins")
    print(f"Heuristic vs UniProt annotation agreement: {agree:.1%}")
    print(pd.crosstab(bench["annotated_localization"],
                      bench["localization"],
                      rownames=["UniProt"], colnames=["heuristic"]))

    # Cluster on the annotated subset with curated labels as truth
    df = bench.reset_index(drop=True)
    df["true_class"] = df["annotated_localization"]
    print(f"\nClustering on annotated subset: {len(df)} proteins")
    print(df.groupby(["organism", "true_class"]).size().unstack(fill_value=0))

    cols = [c for c, _ in DESCRIPTORS]
    X = df[cols].to_numpy()
    scores, evr = reduce_dims(X, method="umap")
    df[["D1", "D2"]] = scores

    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    rng = np.random.default_rng(42)
    df["cluster"] = kmeans_pp(Xs, k=3, rng=rng)
    sil = silhouette_score(Xs, df["cluster"].to_numpy())
    print(f"Silhouette score (k=3): {sil:.3f}")

    # Cluster vs true class purity table
    cross = pd.crosstab(df["cluster"], df["true_class"])
    print("\nCluster vs true class:\n", cross)

    # --- Figure 1: PCA ---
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
                        c=palette[c], label=f"cluster {c}")
    axes[1].legend(markerscale=2)
    axes[1].set_title(f"k-means clusters (k=3, silhouette={sil:.2f})")
    for ax in axes:
        ax.set_xlabel("UMAP-1" if evr is None else f"PC1 ({evr[0]*100:.0f}% var)")
        ax.set_ylabel("UMAP-2" if evr is None else f"PC2 ({evr[1]*100:.0f}% var)")
    fig.suptitle("UMAP of 3D structural descriptors (UniProt-annotated subset)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "clustering_pca.png", dpi=150)

    # --- Figure 2: per-class distributions ---
    n_panels = len(DESCRIPTORS) + 1
    n_cols = 4
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    axes = axes.ravel()
    for ax, (col, label) in zip(axes, DESCRIPTORS):
        data = [df.loc[df["true_class"] == c, col].dropna() for c in CLASSES]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for pc, cls in zip(parts["bodies"], CLASSES):
            pc.set_facecolor(COLORS[cls]); pc.set_alpha(0.6)
        parts["cmedians"].set_color("black")
        ax.set_xticks([1, 2, 3], [c[:9] for c in CLASSES], fontsize=9)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    ax = axes[len(DESCRIPTORS)]
    ax.axis("off")
    med = df.groupby("true_class")[cols].median().round(3).T
    med.index = [lbl for _, lbl in DESCRIPTORS]
    ax.text(0.0, 1.0, "Medians\n\n" + med.to_string(),
            fontfamily="monospace", fontsize=9, va="top")
    fig.suptitle("Descriptor distributions by predicted localization class")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "class_distributions.png", dpi=150)
    print(f"\nFigures saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
