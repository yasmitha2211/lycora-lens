"""Exercise the unchanged production thermal predictor with a real dataset image."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Existing project imports Transformers before Torch to avoid OpenMP DLL conflict.
from Fusion import fusion  # noqa: F401
from Thermal_Model.prediction.predict_severity import predict_from_image_path


def main() -> None:
    csv_path = ROOT / "Thermal_Model" / "results" / "thermal_dataset.csv"
    image_dir = ROOT / "Thermal_Model" / "TMSL21" / "Flir images"
    import pandas as pd

    sample = pd.read_csv(csv_path).iloc[0]
    path = image_dir / sample.filename
    result = predict_from_image_path(path)
    expected = {"label", "confidence", "probabilities", "predicted_index"}
    missing = expected - result.keys()
    if missing:
        raise AssertionError(f"Predictor result is missing fields: {sorted(missing)}")
    if result["label"] not in {"LOW", "MEDIUM", "HIGH"}:
        raise AssertionError(f"Unexpected label: {result['label']}")
    if len(result["probabilities"]) != 3:
        raise AssertionError("Expected three class probabilities.")
    print(json.dumps({"image": sample.filename, "pseudo_label": sample.severity, "prediction": result}, indent=2))


if __name__ == "__main__":
    main()
