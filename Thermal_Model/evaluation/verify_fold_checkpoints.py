"""Load and validate every completed grouped-fold classifier checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "Thermal_Model" / "evaluation" / "grouped_cv" / "fold_checkpoints"
EXPECTED_DIMS = {
    "dino_frozen_linear_probe": 384,
    "mobilenet_v2_frozen_linear_probe": 1280,
    "palette_histogram_baseline": 54,
}
EXPECTED_CLASSES = ["HIGH", "LOW", "MEDIUM"]


def main() -> None:
    files = sorted(CHECKPOINT_DIR.glob("*.joblib"))
    if len(files) != 15:
        raise AssertionError(f"Expected 15 fold classifiers, found {len(files)}")
    checked = []
    for path in files:
        method = next((name for name in EXPECTED_DIMS if path.name.startswith(name + "_fold")), None)
        if method is None:
            raise AssertionError(f"Unrecognized checkpoint name: {path.name}")
        estimator = joblib.load(path)
        scale = estimator.named_steps["standardscaler"]
        classifier = estimator.named_steps["logisticregression"]
        if int(scale.n_features_in_) != EXPECTED_DIMS[method]:
            raise AssertionError(f"Unexpected feature size in {path.name}: {scale.n_features_in_}")
        if classifier.classes_.tolist() != EXPECTED_CLASSES:
            raise AssertionError(f"Unexpected class order in {path.name}: {classifier.classes_.tolist()}")
        checked.append({"file": path.name, "classes": classifier.classes_.tolist(), "input_features": int(scale.n_features_in_)})
    print(json.dumps({"loaded_checkpoints": len(checked), "checks": checked}, indent=2))


if __name__ == "__main__":
    main()
