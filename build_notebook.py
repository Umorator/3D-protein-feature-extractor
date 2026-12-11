"""Build results_overview.ipynb — an executable notebook with all results.

The notebook uses only committed files (results_survey/*.csv + figures) so it
runs standalone from a fresh clone.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()

MD = nbf.v4.new_markdown_cell
CODE = nbf.v4.new_code_cell

cells = []

cells.append(MD("""# 3D-protein-feature-extractor — results overview

Executable summary of all results in this repository. It uses only the
committed artifacts (`results_survey/*.csv` + figures), so it runs standalone
after cloning. Run with: `jupyter nbconvert --to notebook --execute results_overview.ipynb`
or simply *Run All* in Jupyter."""))

cells.append(CODE("""from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURVEY = Path("results_survey")
ORGS = ["bsubtilis", "ecoli", "scerevisiae"]
ORG_LABEL = {"bsubtilis": "B. subtilis", "ecoli": "E. coli",
             "scerevisiae": "S. cerevisiae"}

def show_image(path, width=12):
    img = mpimg.imread(path)
    fig, ax = plt.subplots(figsize=(width, width * img.shape[0] / img.shape[1]))
    ax.imshow(img)
    ax.axis("off")
    plt.tight_layout()
    plt.show()
"""))

cells.append(MD("""## 1. Dataset — UniProtKB (Swiss-Prot) annotations per host

Localization labels come from UniProt subcellular-location annotations parsed
by `annotations.py` (membrane wins over signal peptide, then secreted, then
cytoplasmic). Counts below: total annotated, plus the subset with experimental
evidence (ECO:0000269)."""))

cells.append(CODE("""counts = pd.read_csv(SURVEY / "annotation_counts.csv")
table = (counts.pivot(index="organism", columns="class",
                      values=["annotated", "experimental"])
              .reindex(ORGS))
size = counts.groupby("organism")["proteome_size"].first().reindex(ORGS)
table.insert(0, "proteome_size", size)
table"""))

cells.append(MD("""## 2. Survey — structural descriptors per localization class

The survey sampled up to 300 proteins per class per host (all annotated
proteins when fewer), fetched their AlphaFold DB structures and computed the
20 hand-crafted 3D descriptors **twice**: on the full protein and restricted
to the first 50 residues (`n50_` block — the ~30 aa average signal peptide
plus 20 aa of the mature N-terminus; surface values keep the full-structure
SASA context). Medians of the descriptors that separate the classes best:"""))

cells.append(CODE("""KEY = ["surface_hydrophobic_frac", "largest_hydrophobic_patch_frac",
       "surface_charged_frac", "nterm_sasa", "relative_contact_order",
       "n50_surface_hydrophobic_frac", "n50_sasa_per_residue",
       "n50_surface_charged_frac", "n50_relative_contact_order"]

frames = []
for org in ORGS:
    df = pd.read_csv(SURVEY / f"survey_{org}.csv")
    df = df[df.status == "ok"]
    df["organism"] = ORG_LABEL[org]
    frames.append(df)
survey = pd.concat(frames, ignore_index=True)
print(f"{len(survey)} proteins with structures and descriptors")

medians = (survey.groupby(["organism", "localization"])[KEY]
                 .median().round(3))
medians"""))

cells.append(CODE("""show_image(SURVEY / "organism_comparison_by_class.png")"""))

cells.append(CODE("""for org in ORGS:
    show_image(SURVEY / f"{org}_inner.png")"""))

cells.append(MD("""## 3. Unsupervised clustering

k-means (k=3) in standardized feature space, evaluated against the annotated
classes. Descriptors and ESM-IF1 embeddings both recover mainly the
membrane-vs-soluble axis."""))

cells.append(CODE("""show_image(SURVEY / "clustering_pca.png")
show_image(SURVEY / "clustering_embeddings_pca.png")"""))

cells.append(MD("""## 4. Representation comparison — manual vs RCC vs ESM-IF1

Three aligned feature blocks per protein, evaluated with UMAP, silhouette and
a gradient-boosted classifier under 5-fold stratified CV:"""))

cells.append(CODE("""metrics = pd.read_csv(SURVEY / "representations_metrics.csv")
metrics.round(4)"""))

cells.append(CODE("""show_image(SURVEY / "representations_umap.png", width=14)"""))

cells.append(MD("""Feature importance of the combined model, grouped by source,
and the top individual features:"""))

cells.append(CODE("""imp = pd.read_csv(SURVEY / "representations_importances.csv")
share = imp.groupby("source")["importance"].sum()
print("Share by source:")
print((share / share.sum()).round(3).to_string())
print("\\nTop 15 features:")
print(imp.sort_values("importance", ascending=False)
        .head(15)[["feature", "source", "importance"]].round(4).to_string(index=False))
show_image(SURVEY / "representations_importance.png", width=6)"""))

cells.append(MD("""## 4b. ESM-IF1 layer analysis

Mean-pooled embeddings captured at **every encoder hidden state** (state 0 =
pre-layer GVP embedding, states 1–4 = the four encoder layers). Layer-wise
probing of protein LMs often shows intermediate layers carry more
task-relevant signal than the final one — cf. ESM-2 layer 24 outperforming
the final layer for signal-peptide prediction in SPrank. Same benchmark per
layer:"""))

cells.append(CODE("""layer_metrics = pd.read_csv(SURVEY / "representations_layers_metrics.csv")
layer_metrics.round(4)"""))

cells.append(CODE("""show_image(SURVEY / "esmif1_layers_umap.png", width=14)"""))

cells.append(MD("""## 5. Ready-to-use localization classifier

Gradient-boosted trees on the 40 manual descriptors (full-protein +
N-terminal 50 aa block), 5-fold stratified CV (recomputed here from the
committed survey CSVs). The trained model is committed at
`models/localization_gbc.joblib`:
`python predict_localization.py path/to/structure.pdb`"""))

cells.append(CODE("""from train_classifier import ALL_FEATURES
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

df = survey.dropna(subset=ALL_FEATURES)
X = df[ALL_FEATURES].to_numpy()
y = df["localization"].to_numpy()
print(f"Dataset: {len(df)} proteins | {pd.Series(y).value_counts().to_dict()}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_pred = cross_val_predict(GradientBoostingClassifier(random_state=42), X, y, cv=cv)
labels = ["secreted", "membrane", "cytoplasmic"]
print(classification_report(y, y_pred, labels=labels))
pd.DataFrame(confusion_matrix(y, y_pred, labels=labels),
             index=labels, columns=labels)"""))

cells.append(MD("""## 6. Refinement (OpenMM / AMBER14)

Energy minimization of AlphaFold DB models with before/after validation
(heavy-atom clashes, Ramachandran favored fraction, Cα RMSD)."""))

cells.append(CODE("""ref = pd.read_csv(SURVEY / "refinement_validation.csv")
summary = pd.DataFrame({
    "potential_energy_kj": [ref.energy_before_kj.mean(), ref.energy_after_kj.mean()],
    "clashes": [ref.clashes_before.sum(), ref.clashes_after.sum()],
    "rama_favored": [ref.rama_favored_before.mean(), ref.rama_favored_after.mean()],
}, index=["before", "after"]).round(3)
print(f"n = {len(ref)} proteins | mean Ca RMSD {ref.ca_rmsd_a.mean():.2f} A "
      f"(max {ref.ca_rmsd_a.max():.2f} A)")
summary"""))

cells.append(MD("""## Conclusions

- Localization labels follow UniProtKB (Swiss-Prot) annotations with evidence
  information; an experimental-only mode (ECO:0000269) is available.
- Hand-crafted surface descriptors are the strongest *interpretable* signal;
  ESM-IF1 embeddings add complementary fold information (combined model: best
  accuracy). RCCs carry moderate standalone signal and a small orthogonal
  contribution (`rcc_5` ranks #4 in the combined model).
- The membrane-vs-soluble axis dominates all representations; secreted vs
  cytoplasmic remain hard to separate — consistent with translocation
  happening in the unfolded state."""))

nb["cells"] = cells
nbf.write(nb, "results_overview.ipynb")
print("results_overview.ipynb written")
