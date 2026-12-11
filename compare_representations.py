"""Compare feature representations for localization prediction.

Aligns the UniProt-annotated survey proteins across three feature sources:

* manual descriptors (20 dims, computed in descriptors.py)
* RCC — Residue Cluster Classes (26 dims, rcc.py; Smole et al. 2020)
* ESM-IF1 embeddings (512 dims, embeddings.py)

For each representation (and combinations) it reports:

* UMAP 2D scatter colored by localization class
* silhouette score (standardized space, class labels)
* GradientBoosting 5-fold stratified CV accuracy and macro F1

For the combined model it also reports feature importance grouped by source
(manual / RCC / ESM-IF1) and the top individual features.

Outputs:
  results_survey/representations_umap.png        — one UMAP panel per rep
  results_survey/representations_importance.png  — per-source importance bars
  results_survey/representations_metrics.csv     — silhouette / accuracy / F1
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from secretome3d.annotations import parse_annotations
from secretome3d.rcc import RCC_NAMES

BASE = Path(__file__).parent
DATA = BASE / "data"
SURVEY = BASE / "results_survey"
EMB_DIR = SURVEY / "embeddings"
RCC_DIR = SURVEY / "rcc"
LAYER_DIR = SURVEY / "embeddings_layers"

from train_classifier import FEATURES as MANUAL_FEATURES  # noqa: E402
from train_classifier import N50_FEATURES  # noqa: E402

CLASSES = ["secreted", "membrane", "cytoplasmic"]
COLORS = {"secreted": "#4C9BE0", "membrane": "#E0744C", "cytoplasmic": "#8CB369"}


def load_aligned() -> pd.DataFrame:
    """Survey rows with UniProt label + manual + RCC + ESM-IF1 features."""
    frames = []
    for csv_path in sorted(SURVEY.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        df = df[df["status"] == "ok"].dropna(subset=["mean_plddt"])
        organism = csv_path.stem.replace("survey_", "")
        df["organism"] = organism
        labels = parse_annotations(str(DATA / f"{organism}_annotations.tsv"))
        df["true_class"] = df["accession"].map(labels)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["true_class"])
    df = df.dropna(subset=MANUAL_FEATURES + N50_FEATURES)

    emb, rcc, lay = {}, {}, {}
    for acc in df["accession"]:
        e, r = EMB_DIR / f"{acc}.npy", RCC_DIR / f"{acc}.npy"
        l = LAYER_DIR / f"{acc}.npy"
        if e.exists():
            emb[acc] = np.load(e)
        if r.exists():
            rcc[acc] = np.load(r)
        if l.exists():
            lay[acc] = np.load(l)
    df = df[df["accession"].isin(emb) & df["accession"].isin(rcc)].copy()

    df["emb_vec"] = df["accession"].map(emb)
    df["rcc_vec"] = df["accession"].map(rcc)
    df["layer_vec"] = df["accession"].map(lay)
    n_layers = int(df["layer_vec"].notna().sum())
    print(f"Aligned dataset: {len(df)} proteins "
          f"({df['true_class'].value_counts().to_dict()}); "
          f"{n_layers} with per-layer embeddings")
    return df


def block_matrix(df: pd.DataFrame, blocks: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """Build X and (feature names, source labels) from selected blocks."""
    mats, names, sources = [], [], []
    for b in blocks:
        if b == "manual_full":
            mats.append(df[MANUAL_FEATURES].to_numpy())
            names += MANUAL_FEATURES
            sources += ["manual_full"] * len(MANUAL_FEATURES)
        elif b == "manual_n50":
            mats.append(df[N50_FEATURES].to_numpy())
            names += N50_FEATURES
            sources += ["manual_n50"] * len(N50_FEATURES)
        elif b == "rcc":
            mats.append(np.stack(df["rcc_vec"].to_numpy()))
            names += RCC_NAMES
            sources += ["rcc"] * len(RCC_NAMES)
        elif b == "esmif1":
            mats.append(np.stack(df["emb_vec"].to_numpy()))
            names += [f"esmif1_{i}" for i in range(512)]
            sources += ["esmif1"] * 512
    return np.hstack(mats), names, sources


def umap_2d(X: np.ndarray) -> np.ndarray:
    from umap import UMAP
    Xs = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    return UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Xs)


def eval_rep(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import accuracy_score, f1_score, silhouette_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    Xs = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    sil = silhouette_score(Xs, y)
    clf = GradientBoostingClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=cv)
    return {
        "silhouette": sil,
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
    }


def main() -> None:
    df = load_aligned()
    y = df["true_class"].to_numpy()

    reps = {
        "manual_full (20)": ["manual_full"],
        "manual_n50 (20)": ["manual_n50"],
        "manual full+n50 (40)": ["manual_full", "manual_n50"],
        "RCC (26)": ["rcc"],
        "ESM-IF1 final (512)": ["esmif1"],
        "manual+RCC (66)": ["manual_full", "manual_n50", "rcc"],
        "combined (578)": ["manual_full", "manual_n50", "rcc", "esmif1"],
    }

    rows, coords2d = [], {}
    for name, blocks in reps.items():
        X, names, sources = block_matrix(df, blocks)
        print(f"evaluating {name} ...")
        metrics = eval_rep(X, y)
        rows.append({"representation": name, "dims": X.shape[1], **metrics})
        coords2d[name] = umap_2d(X)

    # --- Per-encoder-layer ESM-IF1 evaluation ---
    layer_df = df[df["layer_vec"].notna()].copy()
    layer_rows = []
    if len(layer_df):
        ly = layer_df["true_class"].to_numpy()
        n_states = layer_df["layer_vec"].iloc[0].shape[0]
        layer_coords = {}
        for i in range(n_states):
            X = np.stack([v[i] for v in layer_df["layer_vec"]])
            print(f"evaluating ESM-IF1 layer {i} ...")
            metrics = eval_rep(X, ly)
            layer_rows.append({"representation": f"esmif1_layer_{i}",
                               "dims": 512, **metrics})
            layer_coords[f"layer {i}"] = umap_2d(X)
        layers_df = pd.DataFrame(layer_rows)
        print("\nPer-layer ESM-IF1 metrics:")
        print(layers_df.round(4).to_string(index=False))
        layers_df.to_csv(SURVEY / "representations_layers_metrics.csv", index=False)

        ncol = 3
        nrow = int(np.ceil(len(layer_coords) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4.6 * nrow))
        axes = np.atleast_1d(axes).ravel()
        for ax, (name, uv) in zip(axes, layer_coords.items()):
            for cls in CLASSES:
                m = ly == cls
                ax.scatter(uv[m, 0], uv[m, 1], s=6, alpha=0.55,
                           color=COLORS[cls], label=cls)
            ax.set_title(f"ESM-IF1 {name}", fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(layer_coords):]:
            ax.axis("off")
        axes[0].legend(loc="lower left", fontsize=8, frameon=False)
        fig.suptitle("UMAP per ESM-IF1 encoder layer (colored by UniProt class)")
        fig.tight_layout()
        fig.savefig(SURVEY / "esmif1_layers_umap.png", dpi=160)
        print("saved esmif1_layers_umap.png")

    metrics_df = pd.DataFrame(rows)
    print("\n", metrics_df.round(4).to_string(index=False))
    metrics_df.to_csv(SURVEY / "representations_metrics.csv", index=False)

    # --- UMAP panels ---
    ncol = 3
    nrow = int(np.ceil(len(reps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4.6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, uv) in zip(axes, coords2d.items()):
        for cls in CLASSES:
            m = y == cls
            ax.scatter(uv[m, 0], uv[m, 1], s=6, alpha=0.55,
                       color=COLORS[cls], label=cls)
        ax.set_title(name, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        sil = metrics_df.loc[metrics_df.representation == name, "silhouette"].iloc[0]
        acc = metrics_df.loc[metrics_df.representation == name, "accuracy"].iloc[0]
        ax.set_xlabel(f"sil={sil:.3f}  acc={acc:.3f}", fontsize=9)
    for ax in axes[len(coords2d):]:
        ax.axis("off")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("UMAP per feature representation (colored by UniProt class)")
    fig.tight_layout()
    fig.savefig(SURVEY / "representations_umap.png", dpi=160)
    print("saved representations_umap.png")

    # --- Combined model: importance by source ---
    from sklearn.ensemble import GradientBoostingClassifier

    X_all, names, sources = block_matrix(
        df, ["manual_full", "manual_n50", "rcc", "esmif1"])
    clf = GradientBoostingClassifier(random_state=42).fit(X_all, y)
    imp = pd.DataFrame({"feature": names, "source": sources,
                        "importance": clf.feature_importances_})
    by_source = imp.groupby("source")["importance"].sum().sort_values(ascending=False)
    print("\nImportance share by feature source (combined model):")
    print((by_source / by_source.sum()).round(3).to_string())
    print("\nTop 15 individual features:")
    top = imp.sort_values("importance", ascending=False).head(15)
    print(top[["feature", "source", "importance"]].round(4).to_string(index=False))
    imp.sort_values("importance", ascending=False).to_csv(
        SURVEY / "representations_importances.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    share = by_source / by_source.sum()
    palette = {"manual_full": "#8CB369", "manual_n50": "#4C9BE0",
               "rcc": "#E0744C", "esmif1": "#9B72CF"}
    ax.bar(share.index, share.values,
           color=[palette.get(s, "#888888") for s in share.index])
    for i, v in enumerate(share.values):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=10)
    ax.set_ylabel("Share of total feature importance")
    ax.set_title("Combined model — importance by feature source")
    fig.tight_layout()
    fig.savefig(SURVEY / "representations_importance.png", dpi=160)
    print("saved representations_importance.png")


if __name__ == "__main__":
    main()
