import argparse
import json
from pathlib import Path

# Keep Transformers ahead of Torch, matching Fusion's import order. This avoids
# loading conflicting Intel OpenMP runtimes in the supported Windows environment.
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel
import torch
from PIL import Image
from torch import nn


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"
CLASS_MAPPING_PATH = MODEL_DIR / "class_mapping.json"
CHECKPOINT_PATH = MODEL_DIR / "thermal_dinov3_classifier.pth"


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_runtime_model():
    if not MODEL_CONFIG_PATH.exists() or not CLASS_MAPPING_PATH.exists() or not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "No trained thermal model was found. Train the model first or ensure the saved files are present in "
            f"{MODEL_DIR}."
        )

    config = _load_json(MODEL_CONFIG_PATH)
    class_mapping = _load_json(CLASS_MAPPING_PATH)
    idx_to_label = {int(value): key for key, value in class_mapping.items()}

    model_name = config.get("model_name")
    if not model_name:
        raise ValueError("The saved model config is missing the DINOv3 repo name.")

    try:
        processor = DINOv3ViTImageProcessor.from_pretrained(model_name)
        backbone = DINOv3ViTModel.from_pretrained(model_name)
    except Exception as exc:  # pragma: no cover - only fails when access is missing
        raise RuntimeError(
            "The DINOv3 checkpoint cannot be loaded right now. "
            "You must authenticate to Hugging Face and request access to the gated repo: "
            f"{model_name}."
        ) from exc

    feature_dim = int(config.get("feature_dim", backbone.config.hidden_size))
    num_classes = int(config.get("num_classes", len(class_mapping)))
    classifier = nn.Linear(feature_dim, num_classes)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    classifier.load_state_dict(checkpoint["classifier_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone.to(device)
    classifier.to(device)
    backbone.eval()
    classifier.eval()

    return processor, backbone, classifier, idx_to_label, device


def predict_from_image_path(image_path: str | Path):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    processor, backbone, classifier, idx_to_label, device = load_runtime_model()

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Unable to read image as a valid RGB file: {image_path}") from exc

    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        outputs = backbone(pixel_values=pixel_values)
        features = outputs.last_hidden_state[:, 0, :]
        logits = classifier(features)
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        confidence, predicted_index = torch.max(probabilities, dim=-1)

    label = idx_to_label.get(int(predicted_index.item()), "UNKNOWN")
    confidence_value = float(confidence.item())
    prob_list = [float(value) for value in probabilities[0].tolist()]

    return {
        "label": label,
        "confidence": confidence_value,
        "probabilities": prob_list,
        "predicted_index": int(predicted_index.item()),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict thermal severity for a FLIR thermal image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the thermal image file to classify.")
    args = parser.parse_args()

    result = predict_from_image_path(args.image)
    print(f"Predicted severity: {result['label']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Probabilities: {result['probabilities']}")


if __name__ == "__main__":
    main()
