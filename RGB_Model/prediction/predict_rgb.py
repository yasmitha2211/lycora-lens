import argparse
import json
from pathlib import Path

from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel
import torch
from PIL import Image
from torch import nn


RGB_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = RGB_ROOT / "models"
CHECKPOINT_PATH = MODEL_DIR / "rgb_dinov3_classifier.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"
PROCESSOR_DIR = MODEL_DIR / "processor"


def load_classifier():
    required_files = [CHECKPOINT_PATH, CLASS_NAMES_PATH, MODEL_CONFIG_PATH]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The trained RGB classifier files are missing. Train the model first. Missing: "
            + ", ".join(missing)
        )

    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if checkpoint.get("model_id") != config.get("model_id"):
        raise ValueError("Checkpoint and model configuration refer to different backbones.")
    if checkpoint.get("class_names") != class_names:
        raise ValueError("Saved class names do not match the checkpoint class mapping.")

    model_id = config["model_id"]
    processor_source = PROCESSOR_DIR if PROCESSOR_DIR.is_dir() else model_id
    try:
        processor = DINOv3ViTImageProcessor.from_pretrained(processor_source)
        backbone = DINOv3ViTModel.from_pretrained(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the saved model's DINOv3 backbone ({model_id}). "
            "Check Hugging Face access and network connectivity."
        ) from exc

    if backbone.config.hidden_size != int(config["feature_dim"]):
        raise ValueError("The loaded DINOv3 feature size does not match the saved configuration.")

    classifier = nn.Linear(int(config["feature_dim"]), len(class_names))
    classifier.load_state_dict(checkpoint["classifier_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone.to(device).eval()
    classifier.to(device).eval()
    return processor, backbone, classifier, class_names, device


def predict_image(image_path: str | Path) -> dict:
    image_path = Path(image_path).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.load()
    except Exception as exc:
        raise ValueError(f"Could not read a valid image from {image_path}") from exc

    processor, backbone, classifier, class_names, device = load_classifier()
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = backbone(pixel_values=inputs["pixel_values"].to(device))
        features = outputs.last_hidden_state[:, 0, :]
        probabilities = torch.softmax(classifier(features), dim=1)[0].cpu()

    predicted_index = int(probabilities.argmax().item())
    return {
        "class_name": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            class_names[index]: float(probability.item())
            for index, probability in enumerate(probabilities)
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict the tomato leaf disease class for one RGB image."
    )
    parser.add_argument("--image", required=True, help="Path to an RGB leaf image.")
    args = parser.parse_args()
    result = predict_image(args.image)
    print(f"Predicted class: {result['class_name']}")
    print(f"Model confidence: {result['confidence']:.4f}")
    for class_name, probability in result["probabilities"].items():
        print(f"  {class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()
