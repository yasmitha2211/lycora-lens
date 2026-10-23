import json
import sys
from pathlib import Path
from typing import Any

# Import Transformers before the existing thermal script, which imports torch
# first. This avoids the known duplicate OpenMP DLL initialization in this env.
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel  # noqa: F401


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from RGB_Model.prediction.predict_rgb import predict_image
from Thermal_Model.prediction.predict_severity import predict_from_image_path


THERMAL_CLASS_MAPPING_PATH = (
    PROJECT_ROOT / "Thermal_Model" / "models" / "class_mapping.json"
)


def _load_thermal_class_mapping() -> dict[int, str]:
    if not THERMAL_CLASS_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Thermal class mapping file was not found: {THERMAL_CLASS_MAPPING_PATH}"
        )

    with THERMAL_CLASS_MAPPING_PATH.open("r", encoding="utf-8") as mapping_file:
        mapping = json.load(mapping_file)

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Thermal class mapping must be a non-empty JSON object.")

    index_to_class: dict[int, str] = {}
    for class_name, index in mapping.items():
        if not isinstance(class_name, str) or not isinstance(index, int):
            raise ValueError("Thermal class mapping must map class names to integer indices.")
        if index in index_to_class:
            raise ValueError(f"Duplicate thermal class index in mapping: {index}")
        index_to_class[index] = class_name

    if sorted(index_to_class) != list(range(len(index_to_class))):
        raise ValueError("Thermal class indices must be contiguous starting at zero.")

    return index_to_class


def _run_rgb_prediction(image_path: Path) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"RGB image file not found: {image_path}")

    prediction = predict_image(image_path)
    disease = prediction.get("class_name")
    probabilities = prediction.get("probabilities")
    confidence = prediction.get("confidence")

    if not isinstance(disease, str) or not disease:
        raise ValueError("RGB predictor returned no disease class.")
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError("RGB predictor did not return class probabilities.")
    if disease not in probabilities:
        raise ValueError(
            "RGB predicted disease is not present in the saved class-name probability mapping."
        )

    return {
        "disease": disease,
        "confidence": float(confidence) if confidence is not None else None,
        "probabilities": {
            str(class_name): float(probability)
            for class_name, probability in probabilities.items()
        },
    }


def _run_thermal_prediction(image_path: Path) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Thermal image file not found: {image_path}")

    index_to_class = _load_thermal_class_mapping()
    prediction = predict_from_image_path(image_path)
    predicted_index = prediction.get("predicted_index")
    probability_values = prediction.get("probabilities")

    if not isinstance(predicted_index, int):
        raise ValueError("Thermal predictor returned no valid predicted class index.")
    if predicted_index not in index_to_class:
        raise ValueError(
            f"Thermal predicted class index {predicted_index} is not in the saved class mapping."
        )
    if not isinstance(probability_values, list):
        raise ValueError("Thermal predictor did not return a probability list.")
    if len(probability_values) != len(index_to_class):
        raise ValueError(
            "Thermal probability count does not match the saved class mapping."
        )

    severity = index_to_class[predicted_index]
    if prediction.get("label") != severity:
        raise ValueError(
            "Thermal predicted label does not match the saved class mapping."
        )

    return {
        "severity": severity,
        "confidence": float(prediction["confidence"]),
        "probabilities": {
            index_to_class[index]: float(probability_values[index])
            for index in range(len(probability_values))
        },
    }


def _fusion_summary(
    rgb_prediction: dict[str, Any] | None,
    thermal_prediction: dict[str, Any] | None,
    rgb_error: str | None,
    thermal_error: str | None,
) -> dict[str, str]:
    if rgb_error or thermal_error:
        failed_modalities = []
        if rgb_error:
            failed_modalities.append("RGB")
        if thermal_error:
            failed_modalities.append("thermal")
        assessment = (
            "Combined assessment is incomplete because "
            + " and ".join(failed_modalities)
            + " inference failed."
        )
        recommendation = (
            "Resolve the reported inference error and review both observations "
            "before drawing conclusions."
        )
    else:
        assessment = (
            f"Disease classification ({rgb_prediction['disease']}) and "
            f"{thermal_prediction['severity']} thermal severity classification "
            "were both returned by their independent models."
        )
        recommendation = (
            "If the observations are concerning, inspect the leaf and review "
            "environmental conditions; consider advice from a plant-health expert."
        )

    return {
        "method": "decision_level_late_fusion",
        "assessment": assessment,
        "recommendation": recommendation,
        "limitations": (
            "The outputs are independent model predictions with different class "
            "spaces. They are reported together, not combined into a validated "
            "joint classifier, and do not establish a causal relationship. "
            "Thermal severity labels are provisional rule-generated labels, not "
            "verified biological ground truth."
        ),
    }


def late_fusion(rgb_image_path: str | Path, thermal_image_path: str | Path) -> dict:
    """Return both independent predictions and a neutral combined assessment.

    This is decision-level reporting only: disease and severity probabilities
    are never averaged or multiplied because they describe different classes.
    A modality failure is retained explicitly in that modality's ``error``.
    """
    rgb_path = Path(rgb_image_path).expanduser().resolve()
    thermal_path = Path(thermal_image_path).expanduser().resolve()

    rgb_result = None
    rgb_error = None
    try:
        rgb_result = _run_rgb_prediction(rgb_path)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, TypeError) as exc:
        rgb_error = f"{type(exc).__name__}: {exc}"

    thermal_result = None
    thermal_error = None
    try:
        thermal_result = _run_thermal_prediction(thermal_path)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, TypeError) as exc:
        thermal_error = f"{type(exc).__name__}: {exc}"

    result: dict[str, Any] = {
        "rgb": rgb_result if rgb_result is not None else {"error": rgb_error},
        "thermal": (
            thermal_result if thermal_result is not None else {"error": thermal_error}
        ),
        "fusion": _fusion_summary(
            rgb_result, thermal_result, rgb_error, thermal_error
        ),
    }
    return result
