# Smart Farming AI Assistant

A tomato-focused machine learning project combining crop disease classification, nutrient-symptom screening, pest detection, irrigation recommendations, and weather analysis in a Streamlit dashboard.

Built by **Divyansh Prashar, Haneesh, and Harnoor Singh** at Thapar Institute of Engineering and Technology.

## Features

- **Disease classification:** SmallCNN baseline, EfficientNet-B0, MobileNetV3-Small, calibrated probabilities, and a disease ensemble.
- **Nutrient screening:** EfficientNet-B0 classifies healthy leaves, magnesium-deficiency-like symptoms, and other stress.
- **Pest detection:** YOLO11n predicts insect classes and bounding boxes.
- **Irrigation:** Random Forest and XGBoost compare pump ON/OFF predictions from sensor readings.
- **Weather:** Next-day temperature, rainfall, and wind estimation with chronological evaluation against persistence.
- **Combined report:** An explicit decision policy combines module evidence, identifies conflicts, and supports JSON export and SQLite history.

## Recorded results

These are existing experimental results from the supplied model artifacts, not new training runs. Validation and held-out test results are identified separately.

| Module | Model | Evaluation | Result |
| --- | --- | --- | --- |
| Disease baseline | SmallCNN | Validation, 2,973 images | 89.03% accuracy |
| Disease ensemble | 40% EfficientNet-B0 + 60% MobileNetV3-Small | Validation, 2,973 images | 99.56% accuracy |
| Nutrient screening | EfficientNet-B0 | Test, 432 images | 89.81% accuracy |
| Pest detection | YOLO11n | Validation | 49.67% mAP50; 30.51% mAP50–95 |
| Irrigation | Random Forest | Test, 450 records | 100% accuracy |
| Wind prediction | Random Forest | Test | 2.884 km/h MAE |

The irrigation dataset is close to a simple controller rule, so the perfect score does not establish performance on independent farms. Disease and pest held-out test results are still pending in the supplied records. There is no single combined accuracy for these different tasks.

See [recorded metric files](docs/results/) and the [project report](docs/Smart_AI_Farming_Assistant_Report.pdf) for detailed results and limitations.

## Quick start

Use Python 3.11 or 3.12 and run these commands from the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install a compatible PyTorch and torchvision pair for your machine using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install the project dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-vision.txt
python -m farm.cli check
python -m streamlit run app.py
```

**Trained checkpoints and full datasets are excluded from Git.** The dashboard shows unavailable modules until their model files are present. To use your existing trained models, extract the contents of your original `artifacts.rar` into `artifacts/` at the repository root. Alternatively, follow the training commands in [the development guide](docs/DEVELOPMENT_GUIDE.md). The repository includes a Patiala weather-history example at `data/examples/patiala_history.csv`.

The optional iteration notebook requires Jupyter:

```bash
python -m pip install jupyterlab ipykernel
python -m jupyter lab Project_Iterations.ipynb
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard |
| `farm/` | Data preparation, model training, inference, evaluation, and decision policy |
| `farm/cli.py` | Command-line interface for the project iterations |
| `config/` | Application settings and example data schemas |
| `scripts/` | Dataset download and inspection helpers |
| `Project_Iterations.ipynb` | Iteration notebook |
| `tests/test_project.py` | Existing integration tests |
| `docs/results/` | Saved validation/test metrics and training histories |
| `docs/Smart_AI_Farming_Assistant_Report.pdf` | Final academic report |
| `docs/DEVELOPMENT_GUIDE.md` | Original setup, dataset, training, and evaluation instructions |

## Development

```bash
python -m farm.cli --help
python -m unittest discover -s tests -v
```

The complete test suite needs the project dependencies, including PyTorch and torchvision. Its generated fixtures check software behavior; they are not agricultural validation data.

## Data and scope

Dataset sources and attribution are retained in [docs/sources.json](docs/sources.json). The project uses PlantVillage tomato images, a symptom-screening dataset, IP102 detection data, irrigation sensor records, and historical weather. Obtain datasets from their original sources and follow their terms.

This is an academic decision-support prototype. Nutrient outputs describe visible symptoms, irrigation outputs reproduce a recorded controller policy, and the combined priority uses explicit rules. Independent field evaluation and calibrated sensor inputs are required before operational use.

The source archive's earlier build notes remain in `docs/BUILD_STATUS.md`; they describe the initial package. The metric files and project report document the subsequent supplied experiments. See [repository preparation notes](docs/REPOSITORY_PREPARATION.md) for what was packaged and checked for this repository.
