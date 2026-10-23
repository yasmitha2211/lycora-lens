# Integration and regression test report

## Changes under test

- The only production source change is import ordering in `Thermal_Model/prediction/predict_severity.py`: Transformers now imports before Torch to avoid the verified Intel OpenMP runtime conflict in this Windows environment.
- No RGB source, checkpoint, class-name mapping, training data, Fusion contract, Website route/template/CSS, database, or active thermal checkpoint was changed.

## Actual checks and outcomes

- Python syntax compilation: passed for the thermal predictor and all audit/evaluation/report scripts.
- Thermal predictor: direct CLI inference passed on `1_block_1_img_20210617_131736_153.jpg`; output HIGH, confidence 0.9422, and exactly three probabilities.
- Thermal input contract tests: `python -m unittest Thermal_Model.evaluation.test_prediction_contract -v` passed (2 tests), covering missing files and undecodable images without fabricating a result.
- Experiment checkpoints: `verify_fold_checkpoints.py` loaded all 15 saved fold classifiers and checked the three-class order and feature dimensions (384 DINOv3, 1280 MobileNetV2, 54 histogram).
- RGB predictor and Fusion: actual `late_fusion` call passed with a Bacterial_spot RGB sample and a thermal sample. RGB returned the expected 10 classes (predicted Bacterial_spot, confidence 0.9177); thermal returned LOW/MEDIUM/HIGH (predicted HIGH, confidence 0.9422); Fusion returned its existing decision-level result and limitations schema. These files come from separate datasets and are an interface smoke test, not a paired plant assessment or accuracy evaluation.
- Existing Website regression suite: `python -m unittest discover -s Website\tests -v` passed, 52 tests, 0 failures, after the production import-order change. The tests cover registration/login, protected routes, paired upload, result display, history, analytics, recommendations, assistant, and language support; expensive model calls are mocked in route tests.
- Browser manual verification: attempted with a temporary Flask instance and isolated disposable database. The browser tab could not connect to the local server (`ERR_CONNECTION_REFUSED` / `ERR_CONNECTION_TIMED_OUT`); temporary files were removed and the farmer database was not used.
- FLIR extraction: `Thermal_Model/processing/test_flir_temperature.py` failed in the vendor executable with Windows `WinError 623` (system DLL relocation). Temperature arrays could not be independently regenerated.
- Existing database contents: untouched; no database migrations or writes were made.

## Scope limits

The Website test suite is not a real-browser paired-upload test. The one-image model checks verify loading and output shape only. Neither one RGB example nor one thermal example establishes model accuracy. Thermal labels remain generated pseudo-labels, not expert-verified severity.
