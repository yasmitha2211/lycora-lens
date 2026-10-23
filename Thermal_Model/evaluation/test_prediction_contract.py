"""Fast thermal predictor input-contract tests; real model inference is tested separately."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Thermal_Model.prediction import predict_severity


class ThermalPredictionContractTests(unittest.TestCase):
    def test_missing_image_is_rejected_before_model_loading(self):
        missing = Path(__file__).resolve().parent / "lycora-intentionally-missing-thermal-image.jpg"
        with patch.object(predict_severity, "load_runtime_model") as load_model:
            with self.assertRaises(FileNotFoundError):
                predict_severity.predict_from_image_path(missing)
            load_model.assert_not_called()

    def test_undecodable_image_is_reported_as_value_error(self):
        with tempfile.TemporaryDirectory(prefix="thermal-contract-", dir=Path(__file__).resolve().parent) as temp_dir:
            invalid = Path(temp_dir) / "invalid.jpg"
            invalid.write_bytes(b"not an image")
            with patch.object(predict_severity, "load_runtime_model", return_value=(None, None, None, None, None)):
                with self.assertRaisesRegex(ValueError, "valid RGB file"):
                    predict_severity.predict_from_image_path(invalid)


if __name__ == "__main__":
    unittest.main()
