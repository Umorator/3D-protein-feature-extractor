"""Toy localization classifier on the 19 structural descriptors.

Gradient-boosted trees, stratified 5-fold cross-validation on the
UniProt-annotated survey subset. Saves a ready-to-use model with joblib.

Usage:
    python train_classifier.py            # train + CV report + save model
    python predict_localization.py <pdb>  # predict localization for a structure
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from secretome3d.annotations import parse_annotations

BASE = Path(__file__).parent
DATA = BASE / "data"
SURVEY = BASE / "results_survey"
MODEL_PATH = BASE / "models" / "localization_gbc.joblib"

FEATURES = [
    "mean_plddt", "relative_contact_order", "absolute_contact_order",
    "long_range_order", "radius_of_gyration", "compactness",
    "nterm_exposure", "sasa_total", "sasa_per_residue",
    "surface_hydrophobic_frac", "surface_charged_frac",
    "buried_hydrophobic_frac", "largest_hydrophobic_patch_frac",
    "nterm_sasa", "surface_roughness", "asphericity", "acylindricity",
    "shape_anisotropy", "contact_density", "dipole_moment",
]

# Same descriptor set computed on the first 50 residues (~30 aa average
# signal peptide + 20 aa of the mature N-terminus), with n50_ prefixes.
N50_FEATURES = [f"n50_{f}" for f in FEATURES]

# Full feature vector used by the classifier: full-protein + N-term block.
ALL_FEATURES = FEATURES + N50_FEATURES


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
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
    df = df.dropna(subset=ALL_FEATURES)
    X = df[ALL_FEATURES].to_numpy()
    y = df["true_class"].to_numpy()
    return df, X, y


def main() -> None:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import classification_report, confusion_matrix

    df, X, y = load_dataset()
    print(f"Dataset: {len(df)} proteins | features: {len(ALL_FEATURES)}")
    print(pd.Series(y).value_counts().to_dict())

    clf = GradientBoostingClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=cv)

    labels = ["secreted", "membrane", "cytoplasmic"]
    print("\n5-fold CV classification report:")
    print(classification_report(y, y_pred, labels=labels))
    print("Confusion matrix:")
    print(pd.DataFrame(confusion_matrix(y, y_pred, labels=labels),
                       index=labels, columns=labels))

    clf.fit(X, y)
    importances = pd.Series(clf.feature_importances_, index=ALL_FEATURES) \
        .sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importances.head(8).round(3).to_string())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "features": ALL_FEATURES}, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print("Use it with: python predict_localization.py <structure.pdb>")


if __name__ == "__main__":
    main()
