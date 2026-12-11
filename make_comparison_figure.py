"""Compare structural descriptor distributions between the two secretomes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results_full"

DESCRIPTORS = [
    ("mean_plddt", "Mean pLDDT"),
    ("relative_contact_order", "Relative contact order"),
    ("absolute_contact_order", "Absolute contact order"),
    ("long_range_order", "Long-range order"),
    ("radius_of_gyration", "Radius of gyration (Å)"),
    ("compactness", "Compactness (Rg / L^1/3)"),
    ("nterm_exposure", "N-terminus exposure"),
]

bs = pd.read_csv(RESULTS / "descriptors_bsubtilis.csv")
ec = pd.read_csv(RESULTS / "descriptors_ecoli.csv")
bs = bs[bs["status"] == "ok"].dropna(subset=["mean_plddt"])
ec = ec[ec["status"] == "ok"].dropna(subset=["mean_plddt"])

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.ravel()

for ax, (col, label) in zip(axes, DESCRIPTORS):
    data = [bs[col].dropna(), ec[col].dropna()]
    parts = ax.violinplot(data, showmedians=True, showextrema=False)
    for pc, color in zip(parts["bodies"], ["#4C9BE0", "#E0744C"]):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)
    parts["cmedians"].set_color("black")
    ax.set_xticks([1, 2], ["B. subtilis", "E. coli"])
    ax.set_title(label, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.02, 0.95, f"n={len(data[0])}, {len(data[1])}",
        transform=ax.transAxes, fontsize=8, va="top", color="gray",
    )

# Summary text panel
ax = axes[len(DESCRIPTORS)]
ax.axis("off")
cols = [c for c, _ in DESCRIPTORS]
summary = pd.DataFrame(
    {
        "B. subtilis": bs[cols].median(),
        "E. coli": ec[cols].median(),
    }
).round(3)
summary.index = [lbl for _, lbl in DESCRIPTORS]
ax.text(
    0.0, 1.0, "Medians\n\n" + summary.to_string(),
    fontfamily="monospace", fontsize=9, va="top",
)

fig.suptitle(
    "Structural descriptors of predicted secreted proteins\n"
    "B. subtilis 168 vs E. coli K-12 (AlphaFold DB structures)",
    fontsize=13,
)
fig.tight_layout()
out = RESULTS / "secretome_comparison.png"
fig.savefig(out, dpi=150)
print(f"Saved {out}")
print(f"B. subtilis: {len(bs)} proteins | E. coli: {len(ec)} proteins")
