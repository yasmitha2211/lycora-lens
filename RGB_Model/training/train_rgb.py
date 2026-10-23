import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel


MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
CLASS_NAMES = [
    "Bacterial_spot",
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf_Mold",
    "MosaicVirus",
    "Septoria_leaf_spot",
    "Spider_mites_Two_spotted_spider_mite",
    "Target_Spot",
    "YellowLeaf__Curl_Virus",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SEED = 42
VALIDATION_FRACTION = 0.2

SCRIPT_PATH = Path(__file__).resolve()
RGB_ROOT = SCRIPT_PATH.parents[1]
DATASET_DIR = RGB_ROOT / "dataset"
MODEL_DIR = RGB_ROOT / "models"
RESULTS_DIR = RGB_ROOT / "results"
SPLITS_DIR = RGB_ROOT / "splits"
PROCESSOR_DIR = MODEL_DIR / "processor"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scan_dataset():
    """Check all expected classes and verify every supported image can be opened."""
    records = []
    problems = []

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"RGB dataset folder was not found: {DATASET_DIR}")

    for class_name in CLASS_NAMES:
        class_dir = DATASET_DIR / class_name
        if not class_dir.is_dir():
            problems.append(f"Missing class folder: {class_dir}")
            continue

        class_files = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        print(f"{class_name}: {len(class_files)} images")
        if not class_files:
            problems.append(f"Class folder contains no supported images: {class_dir}")

        for image_path in class_files:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                problems.append(f"Unreadable image {image_path}: {exc}")
                continue

            records.append(
                {
                    "path": image_path.relative_to(RGB_ROOT).as_posix(),
                    "class_name": class_name,
                    "label": CLASS_NAMES.index(class_name),
                }
            )

    if problems:
        preview = "\n".join(f"- {problem}" for problem in problems[:25])
        remaining = len(problems) - min(len(problems), 25)
        if remaining:
            preview += f"\n- ... and {remaining} more issue(s)"
        raise ValueError(f"Dataset validation failed:\n{preview}")

    paths = [record["path"] for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image paths were found in the dataset.")

    print(f"Verified {len(records)} readable images in {len(CLASS_NAMES)} classes.")
    return pd.DataFrame(records)


def make_splits(records: pd.DataFrame, seed: int, validation_fraction: float):
    counts = records["class_name"].value_counts()
    too_small = [name for name in CLASS_NAMES if counts.get(name, 0) < 2]
    if too_small:
        raise ValueError(
            "Each class needs at least two readable images for a stratified split: "
            + ", ".join(too_small)
        )

    train_records, validation_records = train_test_split(
        records,
        test_size=validation_fraction,
        random_state=seed,
        stratify=records["label"],
        shuffle=True,
    )
    train_paths = set(train_records["path"])
    validation_paths = set(validation_records["path"])
    if train_paths & validation_paths:
        raise RuntimeError("An image path appears in both training and validation splits.")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_records.sort_values("path").to_csv(SPLITS_DIR / "train.csv", index=False)
    validation_records.sort_values("path").to_csv(
        SPLITS_DIR / "validation.csv", index=False
    )
    split_metadata = {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "training_samples": len(train_records),
        "validation_samples": len(validation_records),
        "class_names": CLASS_NAMES,
        "model_id": MODEL_ID,
    }
    (SPLITS_DIR / "split_metadata.json").write_text(
        json.dumps(split_metadata, indent=2), encoding="utf-8"
    )
    return train_records.reset_index(drop=True), validation_records.reset_index(
        drop=True
    )


class LeafDataset(Dataset):
    def __init__(self, records: pd.DataFrame):
        self.records = records.reset_index(drop=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        path = RGB_ROOT / Path(row["path"])
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.load()
        except Exception as exc:
            raise ValueError(f"Unable to read image during training: {path}") from exc
        return image, int(row["label"])


def collate_images(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long)


def extract_features(
    backbone,
    processor,
    records: pd.DataFrame,
    batch_size: int,
    device: torch.device,
    description: str,
):
    """Extract frozen backbone features once so the CPU head training stays light."""
    loader = DataLoader(
        LeafDataset(records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_images,
    )
    feature_batches = []
    label_batches = []
    backbone.eval()

    with torch.inference_mode():
        for batch_images, batch_labels in loader:
            inputs = processor(images=batch_images, return_tensors="pt")
            outputs = backbone(pixel_values=inputs["pixel_values"].to(device))
            # DINOv3's first token is the image-level CLS representation.
            features = outputs.last_hidden_state[:, 0, :].cpu()
            feature_batches.append(features)
            label_batches.append(batch_labels)
            processed = sum(len(part) for part in label_batches)
            print(
                f"\r{description}: {processed}/{len(records)} images",
                end="",
                flush=True,
            )

    print()
    return torch.cat(feature_batches), torch.cat(label_batches)


def evaluate_head(classifier, features, labels, criterion, batch_size):
    classifier.eval()
    total_loss = 0.0
    total_correct = 0
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(labels), batch_size):
            batch_features = features[start : start + batch_size]
            batch_labels = labels[start : start + batch_size]
            logits = classifier(batch_features)
            total_loss += criterion(logits, batch_labels).item() * len(batch_labels)
            batch_predictions = logits.argmax(dim=1)
            total_correct += (batch_predictions == batch_labels).sum().item()
            predictions.extend(batch_predictions.tolist())

    return total_loss / len(labels), total_correct / len(labels), predictions


def save_plots(history: list[dict], confusion: np.ndarray) -> None:
    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="Training")
    axes[0].plot(
        epochs, [entry["validation_loss"] for entry in history], label="Validation"
    )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()

    axes[1].plot(
        epochs, [entry["train_accuracy"] for entry in history], label="Training"
    )
    axes[1].plot(
        epochs,
        [entry["validation_accuracy"] for entry in history],
        label="Validation",
    )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "training_curves.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(CLASS_NAMES)),
        yticks=range(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
        title="Validation confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = confusion.max() / 2 if confusion.size else 0
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            axis.text(
                column,
                row,
                str(confusion[row, column]),
                ha="center",
                va="center",
                color="white" if confusion[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Train a frozen DINOv3 ViT-B/16 RGB tomato leaf classifier."
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate images and write the reproducible splits without training.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epoch count and batch size must be positive integers.")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")

    set_seed(args.seed)
    start_time = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    records = scan_dataset()
    train_records, validation_records = make_splits(
        records, args.seed, args.validation_fraction
    )
    print(
        f"Split: {len(train_records)} training, "
        f"{len(validation_records)} validation images."
    )
    print("Training class counts:")
    print(train_records["class_name"].value_counts().reindex(CLASS_NAMES).to_string())
    print("Validation class counts:")
    print(
        validation_records["class_name"]
        .value_counts()
        .reindex(CLASS_NAMES)
        .to_string()
    )

    if args.prepare_only:
        print(f"Saved split CSV files to: {SPLITS_DIR}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading the requested pretrained model: {MODEL_ID}")
    try:
        processor = DINOv3ViTImageProcessor.from_pretrained(MODEL_ID)
        backbone = DINOv3ViTModel.from_pretrained(MODEL_ID)
    except Exception as exc:
        raise RuntimeError(
            "Could not load the requested DINOv3 ViT-B/16 checkpoint. "
            "Check internet connectivity and Hugging Face access. No substitute model is used."
        ) from exc

    if backbone.config.hidden_size != 768 or backbone.config.patch_size != 16:
        raise RuntimeError(
            "Loaded model configuration is not the expected DINOv3 ViT-B/16 "
            f"(hidden_size=768, patch_size=16): hidden_size={backbone.config.hidden_size}, "
            f"patch_size={backbone.config.patch_size}"
        )

    backbone.to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    processor.save_pretrained(PROCESSOR_DIR)

    # The backbone is frozen, so cache its features once rather than rerunning
    # an expensive ViT-B forward pass on every classification-head epoch.
    train_features, train_labels = extract_features(
        backbone, processor, train_records, args.batch_size, device, "Train features"
    )
    validation_features, validation_labels = extract_features(
        backbone,
        processor,
        validation_records,
        args.batch_size,
        device,
        "Validation features",
    )

    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    validation_features = validation_features.to(device)
    validation_labels = validation_labels.to(device)

    classifier = nn.Linear(backbone.config.hidden_size, len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        classifier.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    history = []
    best_validation_accuracy = -1.0
    best_epoch = 0
    checkpoint_path = MODEL_DIR / "rgb_dinov3_classifier.pth"
    history_path = RESULTS_DIR / "training_history.csv"

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        permutation = torch.randperm(len(train_labels), generator=generator, device=device)
        train_loss_sum = 0.0
        train_correct = 0

        for start in range(0, len(permutation), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            batch_features = train_features[indices]
            batch_labels = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(batch_labels)
            train_correct += (logits.argmax(dim=1) == batch_labels).sum().item()

        train_loss = train_loss_sum / len(train_labels)
        train_accuracy = train_correct / len(train_labels)
        validation_loss, validation_accuracy, _ = evaluate_head(
            classifier,
            validation_features,
            validation_labels,
            criterion,
            args.batch_size,
        )
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        history.append(metrics)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_accuracy={train_accuracy:.4f} | "
            f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            torch.save(
                {
                    "model_id": MODEL_ID,
                    "class_names": CLASS_NAMES,
                    "feature_dim": backbone.config.hidden_size,
                    "classifier_state_dict": classifier.state_dict(),
                    "best_epoch": best_epoch,
                    "validation_accuracy": best_validation_accuracy,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classifier.load_state_dict(checkpoint["classifier_state_dict"])
    validation_loss, validation_accuracy, validation_predictions = evaluate_head(
        classifier,
        validation_features,
        validation_labels,
        criterion,
        args.batch_size,
    )
    true_labels = validation_labels.cpu().numpy()
    confusion = confusion_matrix(
        true_labels, validation_predictions, labels=list(range(len(CLASS_NAMES)))
    )
    report = classification_report(
        true_labels,
        validation_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(confusion, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )
    save_plots(history, confusion)

    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(CLASS_NAMES, indent=2), encoding="utf-8"
    )
    model_config = {
        "model_id": MODEL_ID,
        "backbone": "DINOv3 ViT-B/16",
        "feature_dim": backbone.config.hidden_size,
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "processor_directory": "processor",
        "training_seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "training_samples": len(train_records),
        "validation_samples": len(validation_records),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "training_duration_seconds": round(time.perf_counter() - start_time, 2),
        "backbone_frozen": True,
    }
    (MODEL_DIR / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )

    print("\nTraining complete.")
    print(f"Training samples: {len(train_records)}")
    print(f"Validation samples: {len(validation_records)}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_validation_accuracy:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Final validation loss: {validation_loss:.4f}")
    print(f"Final validation accuracy: {validation_accuracy:.4f}")
    print(f"Training duration: {model_config['training_duration_seconds']} seconds")
    print(f"Report, plots, and history saved in: {RESULTS_DIR}")
    print("\nValidation classification report:\n")
    print(report)
    print(
        "Validation metrics describe performance on the selected dataset split; "
        "they are not a guarantee of real-world disease diagnosis."
    )


if __name__ == "__main__":
    main()
