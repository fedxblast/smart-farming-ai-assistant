# Build status

Prepared on 6 October 2026 for the confirmed tomato / public data / local NVIDIA scope.

## Implemented and verified

- All ten iteration specifications and the timeline/architecture PDF.
- CNN training → checkpoint → reload → probabilities → calibration → ensemble → held-out evaluation → Grad-CAM, verified with explicit software-test fixtures.
- EfficientNet-B0 and MobileNetV3 forward execution.
- Random Forest/XGBoost training, model selection, schema checks, out-of-range handling and evaluation, verified with software-test sensor records.
- VOC bounding-box conversion with dimension and split checks.
- YOLO11n one-epoch training, checkpoint reload and detector inference, verified on synthetic detection fixtures. These fixtures do not measure pest recognition.
- Chronological weather training, persistence comparison and test evaluation on real Open-Meteo history.
- Combined policy behavior for missing modules, conflicting disease/nutrient signals and rain/irrigation conflicts.
- SQLite report round-trip, Streamlit initial rendering, missing-input handling and a real-weather report.
- Seven automated integration tests passed. Python files and all notebook code cells compile.

## Included real trained artifact

`artifacts/weather/` contains the weather experiment trained on **2,922 daily records for the Patiala example location, 2018–2025**. It is included so an actual trained branch can run immediately.

Validation retained persistence for temperature and rain, and Random Forest for wind. Frozen test results:

| Target | Selected predictor | Test MAE | Test RMSE |
|---|---|---:|---:|
| Maximum temperature | Persistence | 1.319 °C | 1.906 °C |
| Daily precipitation | Persistence | 2.581 mm | 7.082 mm |
| Maximum wind speed | Random Forest | 2.882 km/h | 3.708 km/h |

The wind persistence comparator had test MAE 3.212 km/h. These are retrospective reanalysis results for one example location. They do not establish live forecast skill or crop-risk accuracy. The included example report forecasts 1 January 2026 because its history ends on 31 December 2025; it is not a current forecast. Historical/date-misaligned forecasts are displayed for reference and excluded from current risk and irrigation decisions.

## Still required for the final fully trained mixed system

| Component | What remains |
|---|---|
| Disease baseline and transfer models | Complete PlantVillage download; local GPU training and final external-field evaluation. |
| Nutrient classifier | Download the real source images; confirm actual folder labels and plant/session grouping; train locally. |
| Pest detector | Download actual detection annotations, verify classes/splits, train locally and measure tomato-relevant field performance. |
| Irrigation classifier | Download the actual CSV, confirm its source columns and soil sensor units; train and validate site relevance. |
| Combined system | Load the resulting checkpoints, verify all five branches on real examples, measure local latency and evaluate against expert-labeled outcomes. |

The project source is runnable; **the final five-module trained model is not yet complete**. Real disease, nutrient, pest and irrigation checkpoints are intentionally not replaced with synthetic-test models. The environment used for implementation has no connected NVIDIA GPU; your local machine was not accessed.

## Data-access findings

The author PlantVillage split/leaf-map URLs and individual tomato image downloads were accessible. Open-Meteo history was fetched successfully. The Mendeley public file-list endpoint returned HTTP 403 in this execution environment; the package therefore links the public dataset landing pages and includes inspection/schema preparation steps rather than guessing the archive layout or sensor units. Full IP102 data was not acquired here.

## Reproduce verification

Run `python -m unittest discover -s tests -v` after installation. The tests generate their own small fixture records in temporary directories and delete them afterward. They prove software behavior, not agricultural effectiveness. The real-weather metrics are stored as JSON beside the trained weather artifact.
