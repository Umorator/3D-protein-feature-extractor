"""Localization figures: organism comparison per class + per-host inner comparison.

Outputs:
* organism_comparison_by_class.png — descriptors × classes grid, B. subtilis
  vs E. coli within each localization class
* bsubtilis_inner.png / ecoli_inner.png — descriptor distributions across the
  three localization classes within each host
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from secretome3d.annotations import parse_annotations

BASE = Path(__file__).parent / "results_survey"
DATA = Path(__file__).parent / "data"

KEY_DESCRIPTORS = [
    ("surface_hydrophobic_frac", "Surface hydrophobic frac."),
    ("surface_charged_frac", "Surface charged frac."),
    ("largest_hydrophobic_patch_frac", "Largest hydrophobic patch"),
    ("buried_hydrophobic_frac", "Buried hydrophobic frac."),
    ("nterm_sasa", "N-terminus rel. ASA"),
    ("shape_anisotropy", "Shape anisotropy"),
]

CLASSES = ["secreted", "membrane", "cytoplasmic"]
ORGS = ("bsubtilis", "ecoli", "scerevisiae")
ORG_TICKS = {"bsubtilis": "Bs", "ecoli": "Ec", "scerevisiae": "Sc"}
ORG_COLORS = {"bsubtilis": "#4C9BE0", "ecoli": "#E0744C",
              "scerevisiae": "#8CB369"}
CLASS_COLORS = {"secreted": "#4C9BE0", "membrane": "#E0744C", "cytoplasmic": "#8CB369"}
ORG_LABEL = {"bsubtilis": "B. subtilis", "ecoli": "E. coli",
             "scerevisiae": "S. cerevisiae"}


def load_data() -> pd.DataFrame:
    frames = []
    for csv_path in sorted(BASE.glob("survey_*.csv")):
        df = pd.read_csv(csv_path)
        df = df[df["status"] == "ok"].dropna(subset=["mean_plddt"])
        organism = csv_path.stem.replace("survey_", "")
        df["organism"] = organism
        labels = parse_annotations(str(DATA / f"{organism}_annotations.tsv"))
        df["true_class"] = df["accession"].map(labels)
        frames.append(df)
    return pd.concat(frames, ignore_index=True).dropna(subset=["true_class"])


def organism_comparison(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        len(KEY_DESCRIPTORS), len(CLASSES), figsize=(14, 2.6 * len(KEY_DESCRIPTORS))
    )
    for row, (col, label) in enumerate(KEY_DESCRIPTORS):
        for c_idx, cls in enumerate(CLASSES):
            ax = axes[row][c_idx]
            data = [
                df.loc[(df.true_class == cls) & (df.organism == org), col].dropna()
                for org in ORGS
            ]
            parts = ax.violinplot(data, showmedians=True, showextrema=False)
            for pc, org in zip(parts["bodies"], ORGS):
                pc.set_facecolor(ORG_COLORS[org])
                pc.set_alpha(0.65)
            parts["cmedians"].set_color("black")
            ax.set_xticks(range(1, len(ORGS) + 1),
                          [ORG_TICKS[o] for o in ORGS])
            ax.grid(axis="y", alpha=0.3)
            if row == 0:
                ax.set_title(cls, fontsize=12)
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.suptitle(
        "Descriptor distributions per localization class: "
        + " vs ".join(f"{ORG_LABEL[o]} ({ORG_TICKS[o]})" for o in ORGS),
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(BASE / "organism_comparison_by_class.png", dpi=150)
    print(f"Saved {BASE / 'organism_comparison_by_class.png'}")


def inner_comparison(df: pd.DataFrame, organism: str) -> None:
    sub = df[df.organism == organism]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for ax, (col, label) in zip(axes.ravel(), KEY_DESCRIPTORS):
        data = [sub.loc[sub.true_class == cls, col].dropna() for cls in CLASSES]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for pc, cls in zip(parts["bodies"], CLASSES):
            pc.set_facecolor(CLASS_COLORS[cls])
            pc.set_alpha(0.65)
        parts["cmedians"].set_color("black")
        ax.set_xticks([1, 2, 3], [c[:9] for c in CLASSES], fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"{ORG_LABEL[organism]}: descriptors across localization classes "
        f"(n={len(sub)})",
        fontsize=13,
    )
    fig.tight_layout()
    out = BASE / f"{organism}_inner.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    df = load_data()
    organism_comparison(df)
    for org in ("bsubtilis", "ecoli", "scerevisiae"):
        inner_comparison(df, org)
