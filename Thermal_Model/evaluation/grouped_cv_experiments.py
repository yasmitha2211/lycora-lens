"""Compare frozen DINO features and image-palette baselines without group leakage."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

# Load pretrained model stack first; this order avoids the local OpenMP conflict.
from transformers import DINOv3ViTImageProcessor, DINOv3ViTModel
import torch
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torch.nn import functional as F
import joblib

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "Thermal_Model" / "results" / "thermal_dataset.csv"
IMAGE_DIR = ROOT / "Thermal_Model" / "TMSL21" / "Flir images"
OUTPUT_DIR = ROOT / "Thermal_Model" / "evaluation" / "grouped_cv"
CLASSES = ["LOW", "MEDIUM", "HIGH"]
PATTERN = re.compile(r"^(\d+_block_\d+)_img_", re.IGNORECASE)


class Images(Dataset):
    def __init__(self, names, processor):
        self.names, self.processor = list(names), processor

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(IMAGE_DIR / self.names[i]) as im:
            return self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"].squeeze(0)


class TransformedImages(Dataset):
    def __init__(self, names, transform):
        self.names, self.transform = list(names), transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(IMAGE_DIR / self.names[i]) as im:
            return self.transform(im.convert("RGB"))


def grouped_ids(frame):
    """Join filename-derived acquisition groups and byte-identical images."""
    parent = list(range(len(frame)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(j)] = find(i)

    by_capture, by_hash = {}, {}
    for i, name in enumerate(frame.filename):
        match = PATTERN.match(str(name))
        capture = match.group(1) if match else f"single:{name}"
        if capture in by_capture:
            union(i, by_capture[capture])
        else:
            by_capture[capture] = i
        digest = hashlib.sha256((IMAGE_DIR / name).read_bytes()).hexdigest()
        if digest in by_hash:
            union(i, by_hash[digest])
        else:
            by_hash[digest] = i
    return np.array([find(i) for i in range(len(frame))])


def palette_features(frame):
    """Simple colourized-palette features; not calibrated temperatures."""
    rows = []
    for name in frame.filename:
        with Image.open(IMAGE_DIR / name) as im:
            im = im.convert("RGB").resize((64, 64))
            a = np.asarray(im, dtype=np.float32) / 255.0
        rows.append(np.concatenate([
            a.mean((0, 1)), a.std((0, 1)),
            *[np.histogram(a[:, :, c], bins=16, range=(0, 1), density=True)[0] for c in range(3)],
        ]))
    return np.asarray(rows)


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=CLASSES).tolist(),
    }


def main():
    data = pd.read_csv(CSV_PATH)
    data["severity"] = data.severity.astype(str).str.upper()
    y_for_stratification = data.severity.to_numpy()
    groups = grouped_ids(data)
    processor = DINOv3ViTImageProcessor.from_pretrained(
        "facebook/dinov3-vits16-pretrain-lvd1689m", local_files_only=True
    )
    backbone = DINOv3ViTModel.from_pretrained(
        "facebook/dinov3-vits16-pretrain-lvd1689m", local_files_only=True
    ).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    backbone.to(device)
    loader = DataLoader(Images(data.filename.tolist(), processor), batch_size=8, shuffle=False, num_workers=0)
    vectors = []
    started = time.monotonic()
    with torch.inference_mode():
        for batch_index, pixels in enumerate(loader, start=1):
            out = backbone(pixel_values=pixels.to(device)).last_hidden_state[:, 0, :]
            vectors.extend(out.cpu().numpy())
            if batch_index % 10 == 0:
                print(f"Extracted DINO features for {len(vectors)}/{len(data)} images ({time.monotonic()-started:.0f}s).", flush=True)
    dino = np.asarray(vectors)
    mobile_weights = MobileNet_V2_Weights.DEFAULT
    mobile_model = mobilenet_v2(weights=mobile_weights).eval().to(device)
    mobile_loader = DataLoader(TransformedImages(data.filename.tolist(), mobile_weights.transforms()), batch_size=16, shuffle=False, num_workers=0)
    mobile_vectors = []
    with torch.inference_mode():
        for batch_index, pixels in enumerate(mobile_loader, start=1):
            features = mobile_model.features(pixels.to(device))
            vectors_batch = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
            mobile_vectors.extend(vectors_batch.cpu().numpy())
            if batch_index % 10 == 0:
                print(f"Extracted MobileNetV2 features for {len(mobile_vectors)}/{len(data)} images.", flush=True)
    mobilenet = np.asarray(mobile_vectors)
    palette = palette_features(data)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outputs = {"dino_frozen_linear_probe": [], "mobilenet_v2_frozen_linear_probe": [], "palette_histogram_baseline": []}
    pred_by_method = {key: np.empty(len(data), dtype=object) for key in outputs}
    fold_reference = np.empty(len(data), dtype=object)
    fold_rows = []
    checkpoint_dir = OUTPUT_DIR / "fold_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for fold, (train_idx, val_idx) in enumerate(cv.split(dino, y_for_stratification, groups), start=1):
        # Recompute pseudo-label cut-points using this fold's training subset only.
        # No validation temperature statistic participates in threshold fitting.
        thresholds = np.percentile(data.iloc[train_idx].thermal_score, [33.33, 66.67])
        train_y = np.asarray(CLASSES)[np.digitize(data.iloc[train_idx].thermal_score, thresholds, right=True)]
        val_y = np.asarray(CLASSES)[np.digitize(data.iloc[val_idx].thermal_score, thresholds, right=True)]
        fold_reference[val_idx] = val_y
        for method, features in [("dino_frozen_linear_probe", dino), ("mobilenet_v2_frozen_linear_probe", mobilenet), ("palette_histogram_baseline", palette)]:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=42))
            fit_started = time.perf_counter()
            estimator.fit(features[train_idx], train_y)
            fit_seconds = time.perf_counter() - fit_started
            predict_started = time.perf_counter()
            pred = estimator.predict(features[val_idx])
            predict_seconds = time.perf_counter() - predict_started
            checkpoint_path = checkpoint_dir / f"{method}_fold{fold}.joblib"
            joblib.dump(estimator, checkpoint_path)
            pred_by_method[method][val_idx] = pred
            fold_metrics = metrics(val_y, pred)
            outputs[method].append(fold_metrics)
            fold_rows.append({
                "fold": fold, "method": method, "train_n": len(train_idx), "validation_n": len(val_idx),
                "train_only_thresholds": thresholds.tolist(), "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds, "checkpoint": str(checkpoint_path.relative_to(ROOT)), **fold_metrics,
            })
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise RuntimeError(f"Capture group leakage in fold {fold}")

    summary = {
        "protocol": "5-fold StratifiedGroupKFold; group joins filename capture prefixes and exact SHA-256 duplicates; each fold derives percentile label thresholds from training thermal_score values only; fold assignment stratified on original pseudo-labels",
        "n_samples": len(data), "n_groups": int(len(np.unique(groups))), "device": str(device),
        "fold_metrics": fold_rows,
        "out_of_fold_metrics": {method: metrics(fold_reference.tolist(), preds.tolist()) for method, preds in pred_by_method.items()},
        "mean_fold_metrics": {
            method: {key: float(np.mean([f[key] for f in vals])) for key in ("accuracy", "balanced_accuracy", "macro_f1")}
            for method, vals in outputs.items()
        },
        "caveat": "Metrics measure agreement with fold-specific generated pseudo-labels, not expert-confirmed biological severity. Grouping is inferred from filenames plus exact duplicates; near-duplicates may remain.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    pd.DataFrame(fold_rows)[["fold", "method", "train_n", "validation_n", "train_only_thresholds", "fit_seconds", "predict_seconds", "checkpoint"]].to_csv(OUTPUT_DIR / "training_log.csv", index=False)
    pd.DataFrame({"filename": data.filename, "fold_train_threshold_pseudo_label": fold_reference, **{f"{k}_prediction": v for k, v in pred_by_method.items()}}).to_csv(OUTPUT_DIR / "out_of_fold_predictions.csv", index=False)
    lines = ["# Group-aware thermal feature experiments", "", f"- Samples/groups: {len(data)} / {summary['n_groups']}", f"- Device: {device}", f"- Protocol: {summary['protocol']}", ""]
    for method, result in summary["out_of_fold_metrics"].items():
        lines.append(f"- {method} out-of-fold: accuracy {result['accuracy']:.4f}; balanced accuracy {result['balanced_accuracy']:.4f}; macro F1 {result['macro_f1']:.4f}")
        fit_time = sum(row["fit_seconds"] for row in fold_rows if row["method"] == method)
        lines.append(f"  - Aggregate classifier fit time across five folds: {fit_time:.4f}s; fold checkpoints: `fold_checkpoints/{method}_fold1.joblib` through `fold{len(outputs[method])}.joblib`.")
    lines.extend(["", summary["caveat"]])
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
