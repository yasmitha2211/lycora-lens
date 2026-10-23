"""Smoke-test the unchanged real RGB + thermal Fusion interface on local images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Fusion imports Transformers before either production predictor imports Torch.
from Fusion.fusion import late_fusion


def main() -> None:
    rgb_dir = ROOT / "RGB_Model" / "dataset" / "Bacterial_spot"
    thermal_dir = ROOT / "Thermal_Model" / "TMSL21" / "Flir images"
    rgb_path = next(path for path in rgb_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    thermal_path = thermal_dir / "1_block_1_img_20210617_131736_153.jpg"
    result = late_fusion(rgb_path, thermal_path)
    if set(result) != {"rgb", "thermal", "fusion"}:
        raise AssertionError(f"Unexpected Fusion output keys: {sorted(result)}")
    if "error" in result["rgb"] or "error" in result["thermal"]:
        raise RuntimeError(json.dumps(result, indent=2))
    expected_rgb = {"disease", "confidence", "probabilities"}
    expected_thermal = {"severity", "confidence", "probabilities"}
    if not expected_rgb.issubset(result["rgb"]):
        raise AssertionError("RGB output is missing expected fields.")
    if not expected_thermal.issubset(result["thermal"]):
        raise AssertionError("Thermal output is missing expected fields.")
    if len(result["rgb"]["probabilities"]) != 10:
        raise AssertionError("RGB output no longer contains all ten class probabilities.")
    if len(result["thermal"]["probabilities"]) != 3:
        raise AssertionError("Thermal output no longer contains three class probabilities.")
    print(json.dumps({"rgb_image": str(rgb_path.relative_to(ROOT)), "thermal_image": str(thermal_path.relative_to(ROOT)), "result": result}, indent=2))


if __name__ == "__main__":
    main()
