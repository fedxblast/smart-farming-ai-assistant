# SIH26180 · Tomato Smart Farming Assistant

An iterative implementation of the supplied **AI-Powered Smart Farming Assistant** proposal. Scope confirmed with you: **tomato first, public datasets, local NVIDIA GPU**.

Start with `docs/Smart_Farming_Timeline.pdf`, then open `Project_Iterations.ipynb` using the project environment. The dashboard can be launched immediately; modules without trained weights explicitly show unavailable.

## What is delivered

- Ten iteration specifications, an eight-page timeline/architecture PDF, and editable plan data.
- SmallCNN, EfficientNet-B0 and MobileNetV3 disease training, validation calibration, optional probability ensemble, test evaluation and Grad-CAM.
- A magnesium-symptom / healthy / other-stress image-classification pipeline.
- VOC-to-YOLO conversion, YOLO11n pest training, evaluation and inference adapters.
- Random Forest and XGBoost sensor-model comparison with sensor-unit checks.
- Next-day weather training against a persistence baseline, using chronological splits.
- A combined evidence policy, Streamlit interface, SQLite history and JSON export.
- Training/inference/leakage/policy integration tests and an iteration notebook.

**Delivery status:** see `docs/BUILD_STATUS.md`. Code readiness is separate from trained-model readiness. No disease, nutrient, irrigation or pest accuracy is claimed from generated test fixtures. Full local training and field validation remain necessary before calling this a validated farming system.

## 0 · Install for your NVIDIA computer

Use Python **3.11 or 3.12**. Open a terminal inside this extracted folder.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux:

```bash
source .venv/bin/activate
```

Install a **matched CUDA build of PyTorch and torchvision** using the official selector at <https://pytorch.org/get-started/locally/>. Select your OS and a CUDA runtime compatible with your driver. The code was tested here with torch 2.6.0 and torchvision 0.21.0 on CPU; newer GPU hardware may require a newer matched pair. Do not install the CPU wheel on the NVIDIA training machine.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-vision.txt
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name smart-farming --display-name "Smart Farming"
python -m farm.cli check
```

The last command must show `cuda_available: true` on your intended training GPU. Start with batch 16 for image classification and batch 4 for YOLO; reduce the batch if VRAM is insufficient. On Windows the supplied default of `workers=0` avoids notebook DataLoader process issues.

```bash
python -m streamlit run app.py
```

The app shows which model files are available. It never returns invented disease predictions while weights are missing.

## Acquire and audit the datasets

### Disease: PlantVillage, tomato color subset

```bash
python scripts/download_plantvillage.py
```

The downloader uses the author's published color train/test lists, retains the author's test split, and creates a grouped validation split from training leaves. This is approximately 64/16/20, with exact counts determined by leaf groups. It downloads only tomato photos, resumes existing files, preserves provenance and produces `data/disease.csv`.

No credentials are required for these public source URLs. If the source changes or a file fails, the download stops without claiming a complete manifest. Re-run to resume. A deliberately small pipeline check is available with `--limit-per-class 35 --manifest data/disease_smoke.csv --out data/plantvillage_smoke`; do not report this as a full-dataset experiment.

Source: <https://github.com/spMohanty/PlantVillage-Dataset>. There are ten tomato health labels, including healthy and spider-mite damage. Leaf-damage classification does not locate an insect. See `docs/sources.json` for attribution.

### Nutrient screening: documented magnesium symptoms

Download and extract the author's files from <https://data.mendeley.com/datasets/jttrv2w27r/1> into `data/raw/nutrient`. The verified source has magnesium deficiency, healthy, and five other stress categories. It does **not** provide a validated nitrogen/phosphorus/potassium diagnosis for this project.

```bash
python scripts/inspect_dataset.py data/raw/nutrient
```

Copy `config/nutrient_labels.example.json` to `config/nutrient_labels.json` and edit its keys to match the **actual extracted folder names**. Keep its three output labels unchanged. If plant or capture-session identifiers exist, create `data/nutrient_groups.csv` with `path,group_id` and pass `--groups`. Otherwise the audit explicitly reports that only exact-image grouping was possible; this is a limitation, not a guarantee of plant-level independence.

```bash
python -m farm.cli prepare-images --root data/raw/nutrient --label-map config/nutrient_labels.json --out data/nutrient.csv --source https://data.mendeley.com/datasets/jttrv2w27r/1
```

### Pests: detection data with real boxes

Obtain the detection portion of IP102 through <https://github.com/xpwu95/IP102>, or use a verified tomato-pest detection dataset. IP102 is a general insect benchmark: its accuracy must not be presented as tomato-field accuracy.

If your data already has audited YOLO-format splits, place its configuration at `data/pests_yolo/data.yaml`. It must contain `path`, `train`, `val`, `test` and `names`. Images need matching normalized labels (`class cx cy width height`), not merely a folder-level class name.

For Pascal VOC XML, create a CSV with columns `path,xml,split,group_id`; all three split names must occur. Use original supplied split membership when available. Paths may be absolute or relative to the CSV. Create `data/pest_classes.json` as an ordered JSON list of the exact XML object names, then:

```bash
python -m farm.cli convert-voc --manifest data/pest_manifest.csv --classes data/pest_classes.json --out data/pests_yolo
```

The converter verifies image dimensions, boxes, exact duplicates and known-group leakage. Its coordinate convention is VOC 1-based inclusive. Missing XML is an error, not a negative label. Inspect the rendered boxes before training.

### Irrigation: real controller labels and explicit sensor units

Download the source CSV from <https://data.mendeley.com/datasets/fpdwmm7nrb/1> to `data/raw/irrigation.csv`.

```bash
python scripts/inspect_dataset.py data/raw/irrigation.csv
```

Copy `config/irrigation_schema.example.json` to `config/irrigation_schema.json`. Replace every placeholder with the actual column name and documented sensor unit/calibration ID. If a timestamp column exists, add `"timestamp": "actual_column_name"` inside `columns`. Set `target_map` to the actual motor labels. **Do not turn an unknown ADC sensor reading into volumetric soil moisture or a percentage.**

The target is the source's motor-on decision. This pipeline does not invent optimal water amounts, crop stages or rainfall labels. Missing sensor values are imputed using training data only. Exact repeated feature records cannot cross partitions. Without timestamps the grouped split is explicitly documented as not establishing temporal independence.

### Weather: real historical data

The included Patiala example is only an example location. For your farm, substitute its coordinates and fetch several complete years of daily history:

```bash
python -m farm.cli fetch-weather --latitude 30.3398 --longitude 76.3869 --start 2018-01-01 --end 2025-12-31 --out data/weather.csv
```

Source: <https://open-meteo.com/en/docs/historical-weather-api>. The CSV records maximum temperature in °C, precipitation in mm/day and maximum wind speed in km/h. Seven completed days predict the next day. Reanalysis may be delayed; this branch is a retrospective ML experiment and should not be described as a validated real-time forecast system.

## 1 · First disease model

```bash
python -m farm.cli train-image --manifest data/disease.csv --model smallcnn --epochs 15 --batch 16 --device cuda --out artifacts/disease_baseline
```

Set the dashboard iteration to 1. It loads this baseline and exposes its label probabilities. Training writes checkpoints, class order, validation metrics, a confusion-matrix figure and the training history. The test set is not used for fitting or checkpoint selection.

## 2 · Transfer learning and disease mixture

```bash
python -m farm.cli train-image --manifest data/disease.csv --model efficientnet_b0 --epochs 25 --batch 16 --device cuda --out artifacts/disease_efficientnet
python -m farm.cli train-image --manifest data/disease.csv --model mobilenet_v3_small --epochs 25 --batch 16 --device cuda --out artifacts/disease_mobilenet
python -m farm.cli ensemble --first artifacts/disease_efficientnet --second artifacts/disease_mobilenet --out artifacts/disease_ensemble.json
```

Each network is calibrated on validation logits with a scalar temperature. The mixture weight is chosen on validation log loss. The grid includes weights 0 and 1, so the selection can retain a single model if the mixture is worse. The same validation set is used for checkpoint and calibration selection; its reported score is a development score. The untouched test and external data measure generalization.

The 0.70 screening confidence threshold is provisional and configurable in model metadata. It is **not** an out-of-distribution detector. A model can be confidently wrong on another crop or an unsuitable photograph.

## 3 · Nutrient-symptom model

```bash
python -m farm.cli train-image --manifest data/nutrient.csv --task nutrient --model efficientnet_b0 --epochs 20 --batch 16 --device cuda --out artifacts/nutrient
```

The three outputs are `magnesium_deficiency_like`, `healthy`, and `other_stress`. No strong color jitter or contrast enhancement is used: leaf color is relevant evidence. Disease and nutrient models use different datasets; simultaneous outputs need interpretation rather than automatic co-diagnosis.

## 4 · Pest detector

```bash
python -m farm.cli train-pests --data data/pests_yolo/data.yaml --epochs 50 --batch 4 --device 0 --out artifacts/pest
```

YOLO11n starts from general pretrained weights and is fine-tuned on the supplied pest annotations. Only the resulting `artifacts/pest/best.pt` is loaded by the app. A generic COCO checkpoint is never substituted for a pest model. Detection quality uses mAP50, mAP50–95, precision and recall.

## 5 · Irrigation model

```bash
python -m farm.cli train-irrigation --csv data/raw/irrigation.csv --schema config/irrigation_schema.json --out artifacts/irrigation
```

This compares Random Forest and XGBoost on validation positive-class F1 and selects a decision threshold. Probabilities are not claimed to be calibrated. The dashboard requires the same sensor-unit ID and rejects inputs outside training ranges. The output supports a review of irrigation; it is not automatic pump control or a water-volume prescription.

## 6 · Weather model

```bash
python -m farm.cli train-weather --csv data/weather.csv --out artifacts/weather
```

Each weather target chooses between Random Forest and persistence using validation MAE. The split is chronological with a seven-row embargo between partitions. The feature window contains only values available through the last completed input day. Use the trained model only with history from its training location.

## 7 · Mixed-model report

Create `data/sensors.json` with numeric `soil_moisture`, `temperature_c`, and `humidity_pct` values in the trained schema. Inputs are optional; absent inputs stay missing.

```bash
python -m farm.cli report --leaf path/to/tomato.jpg --pest path/to/pest.jpg --sensors data/sensors.json --soil-unit YOUR_DOCUMENTED_UNIT --weather data/weather.csv --out artifacts/latest_report.json
```

This is **decision-level multimodal integration**: disease ensemble + nutrient CNN + pest detector + irrigation classifier + weather predictors + an explicit policy. It is not an end-to-end learned multimodal network. Independently sampled public datasets cannot be treated as paired farms. A learned fusion layer would require image/sensor/weather records and expert outcomes from the same farm/time.

The policy keeps confidence separate from severity, flags disease/deficiency ambiguity, and highlights a pump-on signal overlapping predicted rain. Missing models never imply healthy crops. The headline priority can only be LOW after all five modules supply evidence; partial normal evidence stays UNKNOWN. Thresholds in `config/app.json` are demonstration rules requiring local validation.

## 8 · Dashboard and report history

```bash
python -m streamlit run app.py
```

Upload a leaf and optional pest close-up, supply compatible sensors, and upload a weather CSV if required. Click **Create farm report**, inspect the evidence, download JSON, or explicitly save the report into SQLite. Raw photos are not stored by the report-history function. To inspect an earlier implementation, change the iteration selector.

## 9 · Frozen final evaluation

Freeze architecture, calibration and thresholds before running these commands:

```bash
python -m farm.cli evaluate-image --artifact artifacts/disease_ensemble.json --manifest data/disease.csv --out artifacts/disease_final_test.json --device cuda
python -m farm.cli evaluate-image --artifact artifacts/nutrient --manifest data/nutrient.csv --out artifacts/nutrient/test.json --device cuda
python -m farm.cli evaluate-pests --artifact artifacts/pest --data data/pests_yolo/data.yaml --device 0
python -m farm.cli evaluate-irrigation
python -m farm.cli evaluate-weather
python -m unittest discover -s tests -v
python -m pip freeze > artifacts/environment-lock.txt
```

For a fair disease comparison, evaluate the frozen baseline and transfer checkpoints on the same test manifest too; do not tune them afterward based on these test scores. Final classification reports include accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, log loss, calibration error and ROC AUC when mathematically defined. Regression reports include MAE and RMSE. There is no defensible single “mixed-model accuracy” without jointly labeled outcome data.

For field-domain evaluation, get the original PlantDoc data from <https://github.com/pratikkayal/PlantDoc-Dataset>, explicitly map only overlapping tomato classes with a JSON label map, then use `prepare-images --external` and `evaluate-image --split external --training-manifest data/disease.csv`. Unknown classes must not be silently mapped to healthy. Cross-source exact-file overlap is checked; near-duplicate review is still needed.

## Project files

| Path | Role |
|---|---|
| `Project_Iterations.ipynb` | Ordered local training notebook |
| `app.py` | Streamlit interface |
| `farm/data.py` | Grouped manifests and audit |
| `farm/vision.py` | Training, calibration, ensemble, inference, Grad-CAM |
| `farm/pests.py` | VOC conversion and YOLO integration |
| `farm/tabular.py` | Irrigation model selection and inference |
| `farm/weather.py` | Historical weather, forecasting and evaluation |
| `farm/engine.py` | Model adapters, evidence policy and SQLite reports |
| `farm/cli.py` | Runnable commands for each iteration |
| `config/` | Model locations, policy and explicit schema templates |
| `tests/` | Integration and leakage checks |
| `docs/` | Timeline, model explanations, sources and build status |

Load only checkpoints produced by you or a trusted source. The project's PyTorch loader uses tensor-only loading; joblib model files are Python objects and must be trusted. Keep dataset attribution and applicable original licenses with any redistributed data or trained model. Optional Ultralytics usage has its own licensing terms.
