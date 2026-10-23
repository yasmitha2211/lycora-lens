# Thermal model audit and experiment plan

## Scope and preservation

This report was written after inspecting the existing dataset, label-generation script, training and prediction code, saved metadata and reports, fusion caller, website routes/templates/database configuration, and tests. Git status could not be recorded because the project directory has no `.git` repository. Before any source modification, the original checkpoint baseline and dataset audit were recorded. The only production source change afterward is a backward-compatible import-order correction in the thermal predictor; the checkpoint, config, class mapping, labels, RGB/Fusion/Website sources, and database remain unchanged. Nine original thermal files were backed up in `Thermal_Model/backups/pre_accuracy_improvement/` before the predictor change.

The website regression baseline completed before thermal source changes: `python -m unittest discover -s Website/tests -v` ran **52 tests, all passed**. This suite mostly mocks the expensive predictors; it does not verify the saved DINOv3 model's validation predictions.

## Current implementation (verified from source)

| Component | Existing behavior |
|---|---|
| Dataset | `Thermal_Model/results/thermal_dataset.csv` references `Thermal_Model/TMSL21/Flir images`; image rows carry FLIR temperature statistics and a severity label. |
| Temperature extraction | `processing/process_all_thermal.py` calls `FlirImageExtractor.get_thermal_np()`, uses all pixels at or below the whole-frame 60th percentile as a proxy leaf mask, and takes their median as `thermal_score`. It is not a spatial leaf segmentation. |
| Pseudo-labels | LOW/MEDIUM/HIGH are cut at the 33.33rd and 66.67th percentiles of all successfully processed scores. This includes samples later assigned to validation. These are temperature quantile labels, not expert disease-severity labels. |
| Split | `train_test_split(test_size=0.2, random_state=42, stratify=severity)` produces 646 train and 162 validation rows. Filenames are checked, but image-content duplicates and capture groups are not. |
| Model | Frozen `facebook/dinov3-vits16-pretrain-lvd1689m` (DINOv3 ViT-S/16, hidden size 384); a trainable 384→3 linear head uses the CLS token. |
| Training | Cross-entropy, AdamW (learning rate 1e-3, weight decay 1e-4), batch 8, 8 epochs, no augmentation, CPU/CUDA automatic selection. Best checkpoint is selected by validation accuracy. |
| Preprocessing | Both train and inference use the Hugging Face DINOv3 image processor and convert the JPEG to RGB. Temperature arrays are not direct model inputs; the model learns from the rendered JPEG appearance. |
| Prediction | `predict_from_image_path` loads the processor and pretrained backbone on each call, loads the classifier checkpoint, returns label/confidence/probabilities/index. The backbone weights are not bundled in the 7 KB classifier checkpoint. |
| Integration | `Fusion.fusion` calls the unchanged predictor and returns a separate `thermal.severity` object; the Flask layer displays that result. The thermal predictor's public result format must remain compatible. |

## Data audit results

The reproducible audit is in `dataset_audit.md` and machine-readable `dataset_audit.json`.

- 808 CSV rows and 808 distinct names; all referenced images exist and decode (808/808 JPEGs). All are RGB mode; 769 are 640×480 and 39 are 320×240.
- Class distribution is balanced: LOW 269, MEDIUM 270, HIGH 269. CSV fields contain no missing values.
- There are **32 exact duplicate-content pairs**, despite unique filenames. Under the seed-42 random split, **10 pairs cross train/validation**. These duplicate copies are leakage in the reported evaluation.
- Filename-derived capture groups are shared across train and validation: **36 of 127 groups** occur in both. This is a likely correlation source; grouped evaluation is needed. Grouping is inferred from filename prefixes and needs to be treated as a proxy for acquisition unit.
- Full-data pseudo-label thresholds are 28.39909°C and 29.68696°C. Recalculating thresholds from the 646 training rows changes them only to 28.39915°C and 29.68693°C; **0/162 current validation labels change**. Thus the threshold procedure technically uses validation scores, but this seed's label boundary leakage has no observed label effect.
- The recorded `leaf_pixels` count is 2,880–2,896. Since the label-generation code selects every pixel below the whole-frame 60th percentile, this count is consistent with retaining about 60% of the thermal plane; it does not establish that those pixels belong to the leaf.
- Per-class saved `thermal_score` distributions are in the JSON and visualized in `temperature_score_distribution.png`. HIGH has a much wider score distribution (SD 3.028; max 41.818°C) than LOW (SD 0.733) and MEDIUM (SD 0.375); this describes the stored values, not verified biological boundaries.
- A representative 320×240 sample is an RGB JPEG with EXIF identifying FLIR Systems AB / FLIR AX8 / Flir Cronos and 58,664 bytes of embedded EXIF. The image also contains an `FLIR` byte signature. This establishes FLIR metadata, but the embedded payload was not decoded into calibrated temperature values here.
- The real decoder smoke test failed in the vendor executable with Windows `WinError 623` (system DLL relocation), so radiometric extraction and leaf-mask quality could not be independently verified. The RGB JPEGs are rendered colour images from the predictor's perspective; model input does not include the CSV's thermal_score.
- Visual artifacts: `sample_visualization.png` and `temperature_score_distribution.png`.

## Baseline reproduced from the saved checkpoint

`evaluate_current_checkpoint.py` ran the actual saved checkpoint and locally cached DINOv3 backbone on the original seed-42 split, CPU, with no retraining. It reproduced **56.1728% accuracy / balanced accuracy**, macro F1 **0.5543**, weighted F1 **0.5543**, against the generated pseudo-labels. Per-class F1 was LOW 0.5263, MEDIUM 0.4468, HIGH 0.6897. Majority baseline was 33.33%. Detailed metrics, predictions, confusion matrix, SVG, and report are in `baseline_seed42/`.

The production `predict_from_image_path` function was also run against an actual dataset image. It returned HIGH, confidence 0.9422, and a three-entry probability vector. This verifies runtime loading and inference shape, not prediction correctness against biological ground truth.

The reproduced confusion matrix (rows true, columns predicted; LOW/MEDIUM/HIGH) is `[[30,14,10],[21,21,12],[9,5,40]]`. Medium is the weakest class: recall 0.3889 / F1 0.4468; it is most often confused with Low (21 cases), then High (12). This is observed against pseudo-labels. The saved report does not identify biological error causes.

The bundled FLIR extraction smoke test was attempted on a real FLIR image. It failed inside the vendor exiftool executable with Windows `WinError 623` (system DLL relocation). The saved dataset statistics therefore could not be independently regenerated with this SDK in the current environment. Do not interpret the label-generation code as proof that the stored scores are verified radiometric temperatures.

## Group-aware experiments

The completed five-fold evaluation joins exact SHA-256 duplicates and filename-derived capture groups, then computes each fold's percentile thresholds from that fold's training thermal scores only. It compares frozen DINOv3 and cached pretrained MobileNetV2 feature probes with a simple colour histogram baseline. Fold-level linear-probe checkpoints, configuration, fit/predict timings, predictions, class metrics, and confusion matrices are saved in `grouped_cv/`. Per-model comparison is in `model_comparison.csv`. All scores are agreement with generated temperature pseudo-labels, not expert-confirmed disease severity. This evaluation is stricter than the old random split; its scores are not directly interchangeable with the old 162-image score.

The original split had 21/54 Medium samples predicted as Low and 12/54 predicted as High. Exact duplicates and shared capture groups are documented leakage sources; the pseudo-labels are generated from global temperature ranks and the spatially blind whole-frame proxy. These are evidence-backed evaluation/data concerns. No single one is proven to be the cause of all remaining errors.

## Suspected issues (not yet “fixed”)

1. Ten exact duplicate pairs cross the old random split, and related capture groups also cross it; the 56.17% score is likely optimistic for unseen acquisition groups.
2. The target classes encode global temperature ranks, not biological disease severity. The spatially blind 60th-percentile mask may include substantial background.
3. Pseudo-label thresholds were computed before splitting. For seed 42 this does not change any validation labels, but the protocol must be made train-only for new experiments.
4. The current trainer writes directly over the original checkpoint/config/report outputs. Future experiments must use versioned output directories and retain a byte-identical backup.
5. Repeated validation-accuracy checkpoint selection over eight epochs uses the same small split and reports no grouped cross-validation or untouched test set.
6. Inference reloads the large backbone for each request. This is inefficient but not itself an accuracy issue; it should only be changed if safely compatible and validated.

## Experiment decisions and results

1. Completed original checkpoint reproduction and per-class/error reporting; details are in `baseline_seed42/` and `baseline_results.md`.
2. Completed five-fold group-aware evaluation using train-fold-only temperature thresholds. Exact copies and inferred acquisition groups never cross folds.
3. Compared frozen DINOv3, frozen MobileNetV2, and an image-colour histogram baseline on those same folds. RGB histogram features are not represented as calibrated temperatures.
4. The current thermal train set contains 808 examples and the host has no CUDA; MobileNetV2 weights and DINOv3 small/base snapshots are cached, but ResNet-18/EfficientNet-B0 pretrained weights were not cached and network access failed. A frozen MobileNet feature probe was feasible; full/partial fine-tuning was not pursued because of CPU cost and unverified labels. No SVM or Random Forest was fit on temperatures because the required calibrated temperature features could not be extracted.
5. No candidate demonstrated a validated improvement on expert labels, so the original checkpoint remains active. RGB, Fusion, and Website contracts were left intact.

Integration and regression outcomes are in `integration_test_report.md`.

All reported classifier metrics will be described as agreement with generated temperature-percentile pseudo-labels, not accuracy at confirmed biological severity. No model metric can establish disease causation or treatment effectiveness.
