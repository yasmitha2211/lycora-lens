# Lycora Lens thermal model audit and validation

## Outcome

The current model was reproduced, its real prediction entry point was exercised, and group-aware feature experiments were run. **No replacement checkpoint is selected or installed.** The existing validation result is affected by repeated capture groups and exact duplicates crossing the split; all targets are generated temperature-quantile pseudo-labels rather than expert-confirmed biological severity. The available Windows FLIR SDK also failed its extraction smoke test, so its saved temperature values could not be independently regenerated here. A higher score on these labels would not be defensible evidence of better disease-severity accuracy.

The existing thermal predictor has one verified runtime correction: it now imports Transformers before Torch, matching Fusion's working import order and allowing the standalone Windows CLI to run without the local duplicate-OpenMP import failure. The checkpoint, model configuration, class mapping, training script, label CSV, and RGB/Fusion/Website modules were not changed. The project folder has no `.git` directory, so a Git status could not be recorded.

## Audit

- The CSV contains 808 rows, all 808 referenced files exist and decode, and all files are JPEG. Dimensions: 769 at 640x480 and 39 at 320x240.
- Classes are balanced: LOW 269, MEDIUM 270, HIGH 269.
- There are 32 exact duplicate-content pairs; 10 cross the old random 646/162 train/validation split. Filename-derived acquisition groups also overlap: 36 of 127 groups appear on both sides.
- All 808 files decode as RGB-mode JPEGs (769 at 640×480, 39 at 320×240); there are no missing/corrupt images or null CSV fields. A representative file reports FLIR Systems AB, FLIR AX8, and Flir Cronos in EXIF, with a 58,664-byte EXIF block and an `FLIR` signature. This is evidence of FLIR metadata, but not proof that stored CSV temperatures are correctly calibrated.
- Labels are created by thresholding each frame's FLIR temperature plane at its whole-frame 60th percentile, taking the median of all selected pixels, and dividing the full dataset scores into three quantiles. This is not spatial leaf segmentation and is not expert-confirmed disease severity.
- Recomputing the old split thresholds from only its training scores changes 0 of 162 old validation labels. Group folds can have different train-only thresholds; those are recalculated per fold in the group-aware experiment.
- Stored score distributions are plotted in `temperature_score_distribution.png`. HIGH has SD 3.028°C and maximum 41.818°C, compared with LOW SD 0.733°C and MEDIUM SD 0.375°C; these are descriptive CSV statistics and depend on the unverified extractor.
- The original model uses frozen DINOv3 ViT-S/16 CLS features and a trainable linear 384-to-3 classifier, AdamW (1e-3 learning rate, 1e-4 weight decay), cross-entropy, batch size 8, 8 epochs, seed 42, and no augmentation. The saved training log peaks at epoch 6 (validation loss 0.9164, accuracy 0.5617); epoch 8 has validation loss 0.9030 and accuracy 0.5309. The best checkpoint is selected by the same random validation split.
- A 3-per-class visual sample sheet is in `sample_visualization.png`; the stored-score plot is `temperature_score_distribution.png`.

## Reproduced baseline

`evaluate_current_checkpoint.py` loaded the actual saved classifier and cached DINOv3 backbone on CPU and evaluated the exact seed-42 validation split without retraining. It reproduced the saved 56.17% accuracy exactly (162 images; 54 per class), with balanced accuracy 56.17%, macro F1 0.5543, and weighted F1 0.5543. Per-class F1: LOW 0.5263, MEDIUM 0.4468, HIGH 0.6897. The majority baseline is 33.33%. Detailed predictions, metrics, confusion matrix, SVG, and report are under `baseline_seed42/`.

The confusion matrix is `[[30,14,10],[21,21,12],[9,5,40]]` in LOW/MEDIUM/HIGH order. MEDIUM recall is 0.3889; its validation errors were most often predictions of LOW (21) and HIGH (12). These counts identify model confusion against pseudo-labels, not biological causes. A stand-alone copy of the verified baseline summary is `baseline_results.md`.

Supported concerns in the original result are: exact duplicates and inferred acquisition groups cross the random split; the target represents global temperature ranks rather than expert severity; the whole-frame 60th-percentile mask is not a spatial leaf mask; and the checkpoint is selected against the same small validation split over eight epochs. The train-only threshold check changed 0/162 labels in this particular original split, so the threshold protocol is a flaw but caused no measured label changes there. The available evidence does not prove a single root cause for individual errors.

The existing `predict_from_image_path` function and the standalone predictor CLI were run against `1_block_1_img_20210617_131736_153.jpg`. Both returned HIGH with confidence 0.9422 and three class probabilities (LOW 0.0146, MEDIUM 0.0432, HIGH 0.9422). This confirms checkpoint loading and inference format for a real image; one prediction does not validate model accuracy.

## Group-aware comparisons

`grouped_cv_experiments.py` evaluated 5 stratified group folds (808 images, 95 joined groups) on CPU. Filename-derived capture groups and exact SHA-256 duplicates are kept together. For each fold, percentile label thresholds are fitted from the training fold's temperature scores only, then applied to its train and validation rows. Models were trained only on fold training features. Metrics below are out-of-fold agreement with these fold-specific pseudo-labels:

| Feature/model comparison | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Frozen DINOv3 ViT-S/16 + logistic linear probe | 53.96% | 53.84% | 0.5391 |
| Cached pretrained MobileNetV2 + logistic linear probe | 43.19% | 43.05% | 0.4319 |
| RGB histogram/palette feature baseline | 52.35% | 52.12% | 0.5199 |

The old 56.17% random-split score and these grouped results are not directly comparable because their split and fold-specific targets differ. No candidate was shown to improve on a trustworthy held-out biological label set, so replacing the working DINOv3 checkpoint would be unjustified. The per-model comparison, including weighted F1, per-class precision/recall/F1, measured classifier fit time, feature-head inference time, and approximate weight sizes, is in `model_comparison.csv`. The CSV distinguishes classifier-only timings from unmeasured backbone feature-extraction time. Fold configurations, logs, metrics, predictions, and fold-specific joblib classifiers are in `grouped_cv/`. The integration test summary is `integration_test_report.md`.

| Grouped experiment | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | 5-fold classifier fit time |
|---|---:|---:|---:|---:|---:|
| DINOv3 ViT-S/16 frozen linear probe | 53.96% | 53.84% | 0.5391 | 0.5406 | 0.92 s |
| MobileNetV2 frozen linear probe | 43.19% | 43.05% | 0.4319 | 0.4336 | 0.98 s |
| RGB palette histogram baseline | 52.35% | 52.12% | 0.5199 | 0.5223 | 0.47 s |

Times cover only five CPU logistic-regression fit passes on precomputed features; they exclude image decoding, pretrained-backbone loading, and feature extraction. The MobileNet run is the feasible frozen-backbone transfer-learning check. Full/partial fine-tuning and ResNet-18/EfficientNet-B0 were not run: this host has no CUDA device, no pretrained weights for those candidates were found in the inspected local cache, and the pseudo-label/FLIR-extraction limitations make a costly search hard to validate. SVM/random-forest experiments on temperature statistics were not run because physical temperatures and reliable leaf masks could not be independently extracted after the SDK failure. No dependency was installed and no alternative checkpoint was integrated. Model sizes in the CSV include cached backbone weights plus the average fold classifier for DINOv3/MobileNetV2, and the fold classifier only for the palette baseline; they exclude framework/runtime files. Inference times are classifier-only on precomputed features, not end-to-end model latency.

## Validation and remaining limits

- Python compilation passed for the audit, baseline evaluator, grouped evaluator, real-inference check, and thermal predictor.
- The complete existing Website test suite passed before and after the thermal predictor import-order correction: **52 tests, 0 failures**. This covers existing auth, uploads, predictions, history, analytics, recommendations, assistant, and page behavior. The suite uses mocks for expensive model paths; it is not evidence of end-to-end browser accuracy.
- Actual saved-checkpoint CPU inference passed for a real dataset image and returned the expected three-class schema.
- A real `Fusion.late_fusion` call using one local RGB image and one local thermal image returned all ten RGB probabilities, all three thermal probabilities, and the established decision-level fusion summary. The inputs are from separate datasets, so this checks interface compatibility only.
- The two focused thermal input-contract tests passed (missing image and undecodable image); all 15 saved cross-validation classifiers loaded and preserved the three classes and expected feature dimensions.
- Browser verification was attempted against a temporary local Flask instance with a disposable SQLite database. The in-app browser could not connect (`ERR_CONNECTION_REFUSED` / `ERR_CONNECTION_TIMED_OUT`) even while the server reported listening on `127.0.0.1:5000`; this environment does not expose that local server to the browser tab. The temporary database/logs were removed and no existing farmer database was used.
- `Thermal_Model/processing/test_flir_temperature.py` was attempted on an actual image but failed before extraction in the vendor SDK executable with Windows `WinError 623` (system DLL relocation). This is an environment/vendor-runtime failure, not a successful temperature-extraction test.
- The RGB DINOv3 ViT-B/16 checkpoint and class configuration loaded successfully during the real Fusion call, and the result contained all ten configured classes. A single sample is not an RGB accuracy re-evaluation.
- Only MobileNetV2 could be evaluated as an alternative architecture in this run using pretrained weights already cached locally. Network access is unavailable and evaluation hardware is CPU-only; DenseNet, ResNet, EfficientNet, and Swin comparisons and fine-tuning were not run.
- No expert-confirmed severity labels or independent test set are present. Thermal confidence values should not be interpreted as calibrated disease confidence, and these experiments cannot establish disease causation or treatment recommendations.

## Preservation and rollback

Before changing the predictor import order, nine original thermal artifacts were copied to `Thermal_Model/backups/pre_accuracy_improvement/`: checkpoint, config, class mapping, training script, prediction script, processing script, dataset CSV, training log, and classification report. The original trained checkpoint remains at `Thermal_Model/models/thermal_dinov3_classifier.pth`; it was not overwritten. To restore the predictor source if needed, copy the backed-up `predict_severity.py` over `Thermal_Model/prediction/predict_severity.py`. No model rollback is needed because no replacement was installed.

## Commands (PowerShell / VS Code terminal)

From the project root:

```powershell
python -m py_compile Thermal_Model\prediction\predict_severity.py Thermal_Model\evaluation\audit_dataset.py Thermal_Model\evaluation\evaluate_current_checkpoint.py Thermal_Model\evaluation\grouped_cv_experiments.py Thermal_Model\evaluation\verify_real_inference.py Thermal_Model\evaluation\verify_real_fusion.py Thermal_Model\evaluation\verify_fold_checkpoints.py Thermal_Model\evaluation\test_prediction_contract.py Thermal_Model\evaluation\build_final_reports.py
python Thermal_Model\evaluation\audit_dataset.py
python Thermal_Model\evaluation\evaluate_current_checkpoint.py --local-files-only --batch-size 8
python Thermal_Model\evaluation\grouped_cv_experiments.py
python Thermal_Model\evaluation\build_final_reports.py
python Thermal_Model\prediction\predict_severity.py --image "Thermal_Model\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"
python Thermal_Model\evaluation\verify_real_fusion.py
python Thermal_Model\evaluation\verify_fold_checkpoints.py
python -m unittest Thermal_Model.evaluation.test_prediction_contract -v
python -m unittest discover -s Website\tests -v
```

The verified single-image command uses local cached DINOv3 weights; this machine cannot reach Hugging Face. To rebuild the comparison and integration reports after rerunning grouped evaluation, run `python Thermal_Model\evaluation\build_final_reports.py`. `python Thermal_Model\evaluation\verify_real_fusion.py` runs the actual RGB + thermal Fusion smoke test. Running the Flask website remains `python Website\app.py`; use the project's configured environment variables and visit `http://127.0.0.1:5000`.

## Next evidence needed for a true accuracy improvement

Repair or replace the incompatible FLIR SDK runtime so stored radiometric arrays and leaf-region statistics can be independently checked, then collect expert-annotated severity labels under consistent acquisition conditions. Use those labels with capture-group-safe folds and a final untouched holdout before selecting or integrating a new checkpoint.
