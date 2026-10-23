import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel


MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
CLASS_LABELS = ["LOW", "MEDIUM", "HIGH"]
CLASS_TO_INDEX = {label: idx for idx, label in enumerate(CLASS_LABELS)}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def safe_hf_error_message() -> str:
    return (
        "The DINOv3 model checkpoint is gated by Hugging Face. "
        "Log in with a valid access token before running training.\n"
        "Examples:\n"
        "  huggingface-cli login\n"
        "  $env:HF_TOKEN='your_token_here'\n"
        "If your account does not have access, request access to the model repository: "
        "https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m"
    )


def build_model_and_processor(model_name: str):
    try:
        processor = DINOv3ViTImageProcessor.from_pretrained(model_name)
        backbone = DINOv3ViTModel.from_pretrained(model_name)
        return processor, backbone
    except Exception as exc:  # pragma: no cover - depends on HF access
        raise RuntimeError(safe_hf_error_message()) from exc


class ThermalDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, image_dir: Path, processor: DINOv3ViTImageProcessor):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.processor = processor

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image_path = self.image_dir / row["filename"]

        if not image_path.exists():
            raise FileNotFoundError(f"Missing image for training: {image_path}")

        image = Image.open(image_path).convert("RGB")
        processed = self.processor(images=image, return_tensors="pt")
        label_index = CLASS_TO_INDEX[row["severity"]]

        return {
            "pixel_values": processed["pixel_values"].squeeze(0),
            "labels": torch.tensor(label_index, dtype=torch.long),
        }


def compute_metrics(model, classifier, loader, device):
    model.eval()
    classifier.eval()

    all_labels = []
    all_predictions = []
    losses = []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]
            logits = classifier(features)
            loss = criterion(logits, labels)
            losses.append(loss.item())

            predictions = logits.argmax(dim=-1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    return {
        "loss": float(sum(losses) / max(len(losses), 1)),
        "labels": all_labels,
        "predictions": all_predictions,
    }


def main():
    parser = argparse.ArgumentParser(description="Train the DINOv3 thermal severity classifier.")
    parser.add_argument("--csv", type=str, default=str(project_root() / "Thermal_Model" / "results" / "thermal_dataset.csv"))
    parser.add_argument("--image-dir", type=str, default=str(project_root() / "Thermal_Model" / "TMSL21" / "Flir images"))
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--output-dir", type=str, default=str(project_root() / "Thermal_Model" / "models"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    project_dir = project_root()
    csv_path = Path(args.csv)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    df = pd.read_csv(csv_path)
    if "filename" not in df.columns or "severity" not in df.columns:
        raise ValueError("The CSV must contain 'filename' and 'severity' columns.")

    missing_rows = df[~df["filename"].map(lambda name: (image_dir / name).exists())]
    if not missing_rows.empty:
        print("Missing image files detected:")
        print(missing_rows[["filename"]].head(10).to_string(index=False))
        raise FileNotFoundError(f"{len(missing_rows)} image files are missing from {image_dir}.")

    if df["filename"].duplicated().any():
        raise ValueError("Duplicate filenames found in the dataset. Training split would leak duplicates.")

    df = df[df["severity"].isin(CLASS_LABELS)].copy()
    if len(df) == 0:
        raise ValueError("No valid sample rows remain after filtering severity labels.")

    df["severity"] = df["severity"].astype(str).str.upper()
    if set(df["severity"].unique()) != set(CLASS_LABELS):
        raise ValueError(f"Expected classes {CLASS_LABELS}, found {sorted(df['severity'].unique())}")

    train_df, val_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["severity"],
        shuffle=True,
    )

    overlap = set(train_df["filename"]) & set(val_df["filename"])
    if overlap:
        raise ValueError(f"Duplicate filenames leaked between train and validation splits: {len(overlap)} samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, backbone = build_model_and_processor(args.model_name)
    backbone.to(device)

    for param in backbone.parameters():
        param.requires_grad = False
    backbone.eval()

    feature_dim = backbone.config.hidden_size
    classifier = nn.Linear(feature_dim, len(CLASS_LABELS)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    train_dataset = ThermalDataset(train_df, image_dir, processor)
    val_dataset = ThermalDataset(val_df, image_dir, processor)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    best_val_accuracy = -1.0
    best_state = None
    log_rows = []

    for epoch in range(1, args.epochs + 1):
        backbone.eval()
        classifier.train()
        epoch_loss = 0.0
        total_examples = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = backbone(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]
            logits = classifier(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * labels.size(0)
            total_examples += labels.size(0)

        train_loss = epoch_loss / max(total_examples, 1)

        val_metrics = compute_metrics(backbone, classifier, val_loader, device)
        val_loss = val_metrics["loss"]
        validation_labels = val_metrics["labels"]
        validation_predictions = val_metrics["predictions"]
        val_accuracy = float((torch.tensor(validation_labels) == torch.tensor(validation_predictions)).float().mean().item())

        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_accuracy={val_accuracy:.4f}")

        log_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                "classifier_state_dict": {key: value.cpu().clone() for key, value in classifier.state_dict().items()},
                "feature_dim": feature_dim,
                "num_classes": len(CLASS_LABELS),
                "class_mapping": CLASS_TO_INDEX,
                "model_name": args.model_name,
                "backbone_class": backbone.__class__.__name__,
            }

    if best_state is None:
        raise RuntimeError("No training steps completed; the checkpoint was not saved.")

    classifier.load_state_dict(best_state["classifier_state_dict"])
    classifier.to(device)
    classifier.eval()

    validation_metrics = compute_metrics(backbone, classifier, val_loader, device)
    y_true = validation_metrics["labels"]
    y_pred = validation_metrics["predictions"]

    report = classification_report(y_true, y_pred, target_names=CLASS_LABELS, digits=4)
    conf_matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_LABELS))))

    model_checkpoint = output_dir / "thermal_dinov3_classifier.pth"
    mapping_path = output_dir / "class_mapping.json"
    config_path = output_dir / "model_config.json"
    training_log_path = project_dir / "Thermal_Model" / "results" / "training_log.csv"
    classification_report_path = project_dir / "Thermal_Model" / "results" / "classification_report.txt"
    confusion_plot_path = project_dir / "Thermal_Model" / "results" / "confusion_matrix.png"

    torch.save({
        "model_name": args.model_name,
        "backbone_class": backbone.__class__.__name__,
        "feature_dim": feature_dim,
        "num_classes": len(CLASS_LABELS),
        "class_mapping": CLASS_TO_INDEX,
        "classifier_state_dict": classifier.state_dict(),
        "training_rows": len(train_df),
        "validation_rows": len(val_df),
    }, model_checkpoint)

    with mapping_path.open("w", encoding="utf-8") as handle:
        json.dump(CLASS_TO_INDEX, handle, indent=2)

    config_payload = {
        "model_name": args.model_name,
        "backbone_class": backbone.__class__.__name__,
        "feature_dim": feature_dim,
        "num_classes": len(CLASS_LABELS),
        "class_mapping": CLASS_TO_INDEX,
        "image_size": backbone.config.image_size,
        "patch_size": backbone.config.patch_size,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "weak_label_note": (
            "These labels are provisional, rule-generated thermal labels from the existing CSV. "
            "They are not verified biological ground truth."
        ),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
    }
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2)

    pd.DataFrame(log_rows).to_csv(training_log_path, index=False)
    classification_report_path.write_text(report, encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 6))
        plt.imshow(conf_matrix, cmap="Blues")
        plt.xticks(range(len(CLASS_LABELS)), CLASS_LABELS)
        plt.yticks(range(len(CLASS_LABELS)), CLASS_LABELS)
        plt.title("Thermal severity confusion matrix")
        for i in range(conf_matrix.shape[0]):
            for j in range(conf_matrix.shape[1]):
                plt.text(j, i, str(conf_matrix[i, j]), ha="center", va="center", color="black")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.tight_layout()
        plt.savefig(confusion_plot_path)
        plt.close()
    except Exception as exc:  # pragma: no cover
        print(f"Warning: confusion matrix plot could not be saved: {exc}")

    print("\nTraining completed.")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Validation accuracy: {best_val_accuracy:.4f}")
    print(f"Saved checkpoint: {model_checkpoint}")
    print(f"Saved config: {config_path}")
    print(f"Saved class mapping: {mapping_path}")
    print("\nClassification report:\n")
    print(report)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nTraining failed: {exc}\n")
        raise
