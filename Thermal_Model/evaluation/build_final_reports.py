"""Build CSV comparison and integration report from completed experiment artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Thermal_Model" / "evaluation"
CLASSES = ["LOW", "MEDIUM", "HIGH"]


def metrics(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
        "per_class_results": {
            label: {key: float(report[label][key]) for key in ("precision", "recall", "f1-score", "support")}
            for label in CLASSES
        },
    }


def size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def main() -> None:
    baseline = json.loads((OUT / "baseline_seed42" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(OUT / "grouped_cv" / "out_of_fold_predictions.csv")
    run_log = pd.read_csv(OUT / "grouped_cv" / "training_log.csv")
    y = predictions["fold_train_threshold_pseudo_label"].astype(str).tolist()
    group_models = [
        ("DINOv3 ViT-S/16 frozen linear probe", "Frozen cached DINOv3 features; StandardScaler + LogisticRegression(C=1.0)", "dino_frozen_linear_probe_prediction"),
        ("MobileNetV2 frozen linear probe", "Cached ImageNet MobileNetV2 features; StandardScaler + LogisticRegression(C=1.0)", "mobilenet_v2_frozen_linear_probe_prediction"),
        ("RGB palette histogram baseline", "Per-channel 16-bin histograms; StandardScaler + LogisticRegression(C=1.0)", "palette_histogram_baseline_prediction"),
    ]
    rows = []
    dino_weights = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--dinov3-vits16-pretrain-lvd1689m" / "snapshots"
    mobile_weights = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "mobilenet_v2-7ebf99e0.pth"
    model_sizes = {}
    experiment_times = {}
    experiment_inference = {}
    for name, _, method_key in group_models:
        records = run_log.loc[run_log.method == method_key.removesuffix("_prediction")]
        average_probe_mb = sum(Path(p).stat().st_size for p in records.checkpoint) / max(len(records), 1) / (1024 * 1024)
        if name.startswith("DINOv3"):
            base_size = size_mb(dino_weights)
        elif name.startswith("MobileNet"):
            base_size = size_mb(mobile_weights)
        else:
            base_size = 0.0
        model_sizes[name] = base_size + average_probe_mb
        experiment_times[name] = float(records.fit_seconds.sum())
        validation_count = int(records.validation_n.sum())
        predict_total = float(records.predict_seconds.sum())
        experiment_inference[name] = predict_total / max(validation_count, 1)
    for name, method, prediction_column in group_models:
        result = metrics(y, predictions[prediction_column].astype(str).tolist())
        rows.append({
            "model": name,
            "training_method": method,
            "split_protocol": "5-fold StratifiedGroupKFold; 808 images; 95 groups; exact SHA-256 duplicates and inferred capture groups held together; thresholds fit per training fold",
            **result,
            "training_time_seconds": experiment_times[name],
            "model_size_mb": model_sizes[name],
            "inference_time_seconds": experiment_inference[name],
            "notes": "CPU classifier time per sample on precomputed features; excludes backbone/image feature extraction. Agreement with fold-specific pseudo-labels, not expert-confirmed severity.",
        })

    baseline_report = baseline["classification_report"]
    rows.insert(0, {
        "model": "Existing DINOv3 ViT-S/16 checkpoint",
        "training_method": "Original frozen backbone + linear classifier checkpoint; no retraining during baseline evaluation",
        "split_protocol": "Original stratified random split, seed 42; 646 train / 162 validation; 10 exact duplicate pairs cross split",
        "accuracy": baseline["accuracy"],
        "balanced_accuracy": baseline["balanced_accuracy"],
        "macro_f1": baseline["macro_f1"],
        "weighted_f1": baseline["weighted_f1"],
        "per_class_results": {
            label: {key: float(baseline_report[label][key]) for key in ("precision", "recall", "f1-score", "support")}
            for label in CLASSES
        },
        "training_time_seconds": "not present in original training artifacts",
        "model_size_mb": size_mb(dino_weights) + size_mb(ROOT / "Thermal_Model" / "models" / "thermal_dinov3_classifier.pth"),
        "inference_time_seconds": "not separately measured; single-image CLI includes import and model-load time",
        "notes": "Pseudo-label agreement on a leakage-prone random split; not directly comparable with grouped CV.",
    })
    with (OUT / "model_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "per_class_results": json.dumps(row["per_class_results"], sort_keys=True)})

    (OUT / "baseline_results.md").write_text(
        "# Verified original thermal baseline\n\n"
        "The saved DINOv3 ViT-S/16 checkpoint was evaluated without retraining on its original seed-42, stratified random split (646 train / 162 validation). The reproduced accuracy is "
        f"{baseline['accuracy']:.4%}, balanced accuracy {baseline['balanced_accuracy']:.4%}, macro F1 {baseline['macro_f1']:.4f}, and weighted F1 {baseline['weighted_f1']:.4f}. "
        "Ten exact duplicate pairs cross this random split, so this figure is not a leakage-free estimate of performance on unseen capture groups. These metrics measure agreement with the current temperature-percentile pseudo-labels, not expert-confirmed disease severity. See `baseline_seed42/baseline_report.md` for class metrics and confusion matrix artifacts.\n",
        encoding="utf-8",
    )
    config = {
        "seed": 42,
        "folds": 5,
        "groups": "union of filename-derived capture prefixes and exact SHA-256 duplicate image identities",
        "thresholds": "per-fold percentiles of training-fold thermal_score only (33.33, 66.67)",
        "models": [name for name, _, _ in group_models],
        "features": "DINOv3 CLS embeddings; MobileNetV2 global-average pooled pretrained features; RGB colour histograms (not calibrated temperatures)",
        "classifier": "sklearn StandardScaler + LogisticRegression(C=1.0, max_iter=2000)",
        "device": "cpu",
        "note": "No candidate checkpoints were saved or integrated because labels and thermal extraction could not be independently validated.",
    }
    (OUT / "grouped_cv" / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    integration = """# Integration and regression test report

## Changes under test

- The only production source change is import ordering in `Thermal_Model/prediction/predict_severity.py`: Transformers now imports before Torch to avoid the verified Intel OpenMP runtime conflict in this Windows environment.
- No RGB source, checkpoint, class-name mapping, training data, Fusion contract, Website route/template/CSS, database, or active thermal checkpoint was changed.

## Actual checks and outcomes

- Python syntax compilation: passed for the thermal predictor and all audit/evaluation/report scripts.
- Thermal predictor: direct CLI inference passed on `1_block_1_img_20210617_131736_153.jpg`; output HIGH, confidence 0.9422, and exactly three probabilities.
- Thermal input contract tests: `python -m unittest Thermal_Model.evaluation.test_prediction_contract -v` passed (2 tests), covering missing files and undecodable images without fabricating a result.
- Experiment checkpoints: `verify_fold_checkpoints.py` loaded all 15 saved fold classifiers and checked the three-class order and feature dimensions (384 DINOv3, 1280 MobileNetV2, 54 histogram).
- RGB predictor and Fusion: actual `late_fusion` call passed with a Bacterial_spot RGB sample and a thermal sample. RGB returned the expected 10 classes (predicted Bacterial_spot, confidence 0.9177); thermal returned LOW/MEDIUM/HIGH (predicted HIGH, confidence 0.9422); Fusion returned its existing decision-level result and limitations schema. These files come from separate datasets and are an interface smoke test, not a paired plant assessment or accuracy evaluation.
- Existing Website regression suite: `python -m unittest discover -s Website\\tests -v` passed, 52 tests, 0 failures, after the production import-order change. The tests cover registration/login, protected routes, paired upload, result display, history, analytics, recommendations, assistant, and language support; expensive model calls are mocked in route tests.
- Browser manual verification: attempted with a temporary Flask instance and isolated disposable database. The browser tab could not connect to the local server (`ERR_CONNECTION_REFUSED` / `ERR_CONNECTION_TIMED_OUT`); temporary files were removed and the farmer database was not used.
- FLIR extraction: `Thermal_Model/processing/test_flir_temperature.py` failed in the vendor executable with Windows `WinError 623` (system DLL relocation). Temperature arrays could not be independently regenerated.
- Existing database contents: untouched; no database migrations or writes were made.

## Scope limits

The Website test suite is not a real-browser paired-upload test. The one-image model checks verify loading and output shape only. Neither one RGB example nor one thermal example establishes model accuracy. Thermal labels remain generated pseudo-labels, not expert-verified severity.
"""
    (OUT / "integration_test_report.md").write_text(integration, encoding="utf-8")


if __name__ == "__main__":
    main()
