"""Predict protein localization from a 3D structure.

Usage: python predict_localization.py <structure.pdb>

Computes the structural descriptors (full-protein + N-terminal 50 aa block)
from the PDB and predicts secreted / membrane / cytoplasmic with the trained
classifier.
"""

from __future__ import annotations

import sys

import joblib
import numpy as np

from secretome3d.descriptors import compute_descriptors, compute_nterm_descriptors
from train_classifier import FEATURES, MODEL_PATH


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python predict_localization.py <structure.pdb>")
        raise SystemExit(1)
    pdb_path = sys.argv[1]

    bundle = joblib.load(MODEL_PATH)
    clf, features = bundle["model"], bundle["features"]

    desc = compute_descriptors(pdb_path).as_dict()
    desc.update(compute_nterm_descriptors(pdb_path))
    X = np.array([[desc[f] for f in features]])

    pred = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    classes = clf.classes_

    print(f"Structure: {pdb_path}")
    print(f"Predicted localization: {pred}")
    print("Probabilities:")
    for cls, p in sorted(zip(classes, proba), key=lambda t: -t[1]):
        print(f"  {cls:12s} {p:.3f}")


if __name__ == "__main__":
    main()
