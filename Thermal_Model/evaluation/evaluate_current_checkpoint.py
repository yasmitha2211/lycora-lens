"""Reproduce the original seed-42 validation score and save honest metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Import Transformers before libraries that may initialize numerical runtimes.
# This matches the working order in Fusion and avoids duplicate OpenMP loading.
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "Thermal_Model" / "results" / "thermal_dataset.csv"
IMAGE_DIR = ROOT / "Thermal_Model" / "TMSL21" / "Flir images"
MODEL_DIR = ROOT / "Thermal_Model" / "models"
OUTPUT_DIR = ROOT / "Thermal_Model" / "evaluation" / "baseline_seed42"
CLASSES = ["LOW", "MEDIUM", "HIGH"]


class ThermalImages(Dataset):
    def __init__(self, filenames: list[str], labels: list[int], processor):
        self.filenames = filenames
        self.labels = labels
        self.processor = processor

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        path = IMAGE_DIR / self.filenames[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixels, self.labels[index]


def write_confusion_svg(matrix: list[list[int]], path: Path) -> None:
    colors = {"LOW": "#4c8a61", "MEDIUM": "#d9a441", "HIGH": "#b75d3b"}
    cell, left, top = 112, 120, 92
    width, height = left + cell * (len(CLASSES) + 1), top + cell * (len(CLASSES) + 1)
    max_count = max(max(row) for row in matrix) or 1
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="#fff"/>',
              '<style>text{font-family:Arial,sans-serif;fill:#203329}.label{font-size:15px;font-weight:bold}.count{font-size:24px;font-weight:bold}</style>',
              '<text x="210" y="30" class="label">Predicted pseudo-label</text>',
              '<text x="18" y="50" class="label" transform="rotate(-90 18 50)">Reference pseudo-label</text>']
    for index, name in enumerate(CLASSES):
        chunks.append(f'<text x="{left + (index + 1) * cell + cell / 2}" y="{top + cell / 2}" text-anchor="middle" class="label">{name}</text>')
        chunks.append(f'<text x="{left - 12}" y="{top + (index + 1) * cell + cell / 2 + 5}" text-anchor="end" class="label">{name}</text>')
    for row in range(len(CLASSES)):
        for col in range(len(CLASSES)):
            x, y = left + (col + 1) * cell, top + (row + 1) * cell
            opacity = 0.12 + 0.68 * matrix[row][col] / max_count
            color = colors[CLASSES[row]]
            chunks.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" fill-opacity="{opacity:.3f}" stroke="#dce4d7"/>')
            chunks.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 8}" text-anchor="middle" class="count">{matrix[row][col]}</text>')
    chunks.append("</svg>")
    path.write_text("\n".join(chunks), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true", help="Do not attempt a network download for DINOv3 weights.")
    args = parser.parse_args()

    data = pd.read_csv(CSV_PATH)
    data["severity"] = data["severity"].astype(str).str.upper()
    train, validation = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["severity"], shuffle=True
    )
    train_labels = [CLASSES.index(label) for label in train.severity]
    validation_labels = [CLASSES.index(label) for label in validation.severity]

    with (MODEL_DIR / "model_config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    with (MODEL_DIR / "class_mapping.json").open(encoding="utf-8") as handle:
        mapping = json.load(handle)
    checkpoint = torch.load(MODEL_DIR / "thermal_dinov3_classifier.pth", map_location="cpu", weights_only=True)
    if config.get("model_name") != checkpoint.get("model_name"):
        raise ValueError("Checkpoint and config model names do not match.")
    if {str(key): int(value) for key, value in checkpoint["class_mapping"].items()} != mapping:
        raise ValueError("Checkpoint and class mapping do not match.")

    kwargs = {"local_files_only": True} if args.local_files_only else {}
    model_name = config["model_name"]
    processor = DINOv3ViTImageProcessor.from_pretrained(model_name, **kwargs)
    backbone = DINOv3ViTModel.from_pretrained(model_name, **kwargs)
    feature_dim = int(config["feature_dim"])
    classifier = nn.Linear(feature_dim, int(config["num_classes"]))
    classifier.load_state_dict(checkpoint["classifier_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    backbone.to(device).eval()
    classifier.to(device).eval()
    loader = DataLoader(
        ThermalImages(validation.filename.tolist(), validation_labels, processor),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    predicted: list[int] = []
    confidences: list[float] = []
    with torch.inference_mode():
        for pixels, _labels in loader:
            outputs = backbone(pixel_values=pixels.to(device))
            logits = classifier(outputs.last_hidden_state[:, 0, :])
            probabilities = logits.softmax(dim=-1)
            confidence, indices = probabilities.max(dim=-1)
            predicted.extend(indices.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())

    truth_names = validation.severity.tolist()
    prediction_names = [CLASSES[index] for index in predicted]
    matrix = confusion_matrix(truth_names, prediction_names, labels=CLASSES)
    report = classification_report(
        truth_names, prediction_names, labels=CLASSES, target_names=CLASSES,
        output_dict=True, digits=6, zero_division=0,
    )
    counts = validation.severity.value_counts().reindex(CLASSES, fill_value=0)
    metrics = {
        "split": "existing stratified random validation split; seed 42; 20%; no retraining",
        "train_rows": int(len(train)), "validation_rows": int(len(validation)),
        "validation_class_counts": {name: int(counts[name]) for name in CLASSES},
        "device": str(device), "model_name": model_name,
        "accuracy": float(accuracy_score(truth_names, prediction_names)),
        "balanced_accuracy": float(balanced_accuracy_score(truth_names, prediction_names)),
        "macro_f1": float(f1_score(truth_names, prediction_names, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth_names, prediction_names, labels=CLASSES, average="weighted", zero_division=0)),
        "majority_class_baseline_accuracy": float(counts.max() / len(validation)),
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "mean_max_probability": float(np.mean(confidences)),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({
        "filename": validation.filename.tolist(), "true_severity": truth_names,
        "predicted_severity": prediction_names, "confidence": confidences,
    }).to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    write_confusion_svg(matrix.tolist(), OUTPUT_DIR / "confusion_matrix.svg")
    lines = [
        "# Reproduced original thermal checkpoint baseline", "",
        f"- Validation protocol: {metrics['split']}",
        f"- Samples: {len(train)} train / {len(validation)} validation; validation classes {metrics['validation_class_counts']}",
        f"- Model/device: {model_name} / {device}",
        f"- Accuracy: {metrics['accuracy']:.6f}",
        f"- Balanced accuracy: {metrics['balanced_accuracy']:.6f}",
        f"- Macro F1: {metrics['macro_f1']:.6f}",
        f"- Weighted F1: {metrics['weighted_f1']:.6f}",
        f"- Majority baseline: {metrics['majority_class_baseline_accuracy']:.6f}",
        "", "```text", classification_report(truth_names, prediction_names, labels=CLASSES, target_names=CLASSES, digits=4, zero_division=0), "```", "",
        "These are agreement metrics against the generated temperature-percentile pseudo-labels. The random split contains exact-duplicate leakage; see the dataset audit.",
    ]
    (OUTPUT_DIR / "baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
