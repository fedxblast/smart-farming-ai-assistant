"""Create the ordered, portable local-GPU notebook without extra dependencies."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
def code(text):cells.append({'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':text.splitlines(True)})
md('# SIH26180: project iterations\nTomato · public datasets · local NVIDIA GPU. Run from the extracted project folder. Read README.md and the timeline first. Install the CUDA environment and select the **Smart Farming** kernel. Each iteration adds a working component; real model quality must be measured after training. Do not use Run All until manual dataset/schema steps are completed.')
code('''# 0 — Locate the project and create safe cross-platform command helpers.
from pathlib import Path
import subprocess, sys, json
ROOT = Path.cwd()
if not (ROOT / "farm").exists():
    raise RuntimeError("Open this notebook from the smart_farming_assistant project folder.")
def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)
def cli(*args):
    run("-m", "farm.cli", *args)
cli("check")
import torch
assert torch.cuda.is_available(), "Fix the CUDA install before full local image training."
BATCH = 16
''')
md('## Iteration 0 — Download and audit\nThe downloader preserves the author test set and groups validation leaves. This may download many tomato images. Keep all class names, group IDs and source attribution.')
code('''# 0 — Acquire the complete tomato subset and inspect the frozen split.
run("scripts/download_plantvillage.py")
import pandas as pd
manifest = pd.read_csv("data/disease.csv")
display(pd.crosstab(manifest["label"], manifest["split"]))
''')
md('## Iteration 1 — SmallCNN baseline\nTrain, then inspect validation metrics. Do not use test scores to change this run.')
code('''# 1 — Train a baseline classifier from scratch.
cli("train-image", "--manifest", "data/disease.csv", "--model", "smallcnn",
    "--epochs", 15, "--batch", BATCH, "--device", "cuda", "--out", "artifacts/disease_baseline")
''')
md('## Iteration 2 — Transfer learning and disease ensemble\nBoth models use identical labels and split membership. Calibration and mixture selection use validation logits.')
code('''# 2 — Fine-tune EfficientNet and MobileNet, then select the mixture.
for name, out in [("efficientnet_b0", "disease_efficientnet"), ("mobilenet_v3_small", "disease_mobilenet")]:
    cli("train-image", "--manifest", "data/disease.csv", "--model", name,
        "--epochs", 25, "--batch", BATCH, "--device", "cuda", "--out", f"artifacts/{out}")
cli("ensemble", "--first", "artifacts/disease_efficientnet", "--second", "artifacts/disease_mobilenet",
    "--out", "artifacts/disease_ensemble.json")
''')
md('## Iteration 3 — Magnesium-symptom screening\nDownload/extract Mendeley jttrv2w27r version 1. Inspect folders; copy and edit config/nutrient_labels.example.json to config/nutrient_labels.json. See README for plant/session grouping. This supports magnesium-like symptoms, healthy, and other stress; it does not establish an N/P/K diagnosis.')
code('''# 3 — Inspect the actual nutrient dataset; stop here to review labels.
assert Path("data/raw/nutrient").exists(), "Download/extract the source dataset described in README."
run("scripts/inspect_dataset.py", "data/raw/nutrient")
''')
code('''# 3 — Prepare and train after reviewing the exact label map.
assert Path("config/nutrient_labels.json").exists(), "Create the label map from the actual extracted folders."
args = ["prepare-images", "--root", "data/raw/nutrient", "--label-map", "config/nutrient_labels.json",
        "--out", "data/nutrient.csv", "--source", "https://data.mendeley.com/datasets/jttrv2w27r/1"]
if Path("data/nutrient_groups.csv").exists():
    args += ["--groups", "data/nutrient_groups.csv"]
cli(*args)
cli("train-image", "--manifest", "data/nutrient.csv", "--task", "nutrient", "--model", "efficientnet_b0",
    "--epochs", 20, "--batch", BATCH, "--device", "cuda", "--out", "artifacts/nutrient")
''')
md('## Iteration 4 — Pest localization\nDownload real bounding-box data and prepare audited YOLO splits, or use the VOC converter described in README. General IP102 performance is not tomato-field performance.')
code('''# 4 — Fine-tune the pest detector on verified annotations.
assert Path("data/pests_yolo/data.yaml").exists(), "Prepare real pest bounding boxes and the YAML as explained in README."
cli("train-pests", "--data", "data/pests_yolo/data.yaml", "--epochs", 50, "--batch", 4,
    "--device", "0", "--out", "artifacts/pest")
''')
md('## Iteration 5 — Irrigation baseline\nDownload Mendeley fpdwmm7nrb version 1. Inspect its real CSV headers. Create config/irrigation_schema.json with actual units, column mappings and motor-state labels. Unknown sensor units are a data blocker, not a reason to guess.')
code('''# 5 — Verify CSV contents before setting its schema.
assert Path("data/raw/irrigation.csv").exists(), "Download the irrigation CSV described in README."
run("scripts/inspect_dataset.py", "data/raw/irrigation.csv")
''')
code('''# 5 — Compare Random Forest and XGBoost using validation records.
assert Path("config/irrigation_schema.json").exists(), "Complete the actual source schema and documented sensor unit."
cli("train-irrigation", "--csv", "data/raw/irrigation.csv", "--schema", "config/irrigation_schema.json",
    "--out", "artifacts/irrigation")
''')
md('## Iteration 6 — Weather forecasting\nPatiala coordinates below are an example. Replace them with the farm location for a site-specific model. Daily history must contain completed days; reanalysis skill is not live forecast skill.')
code('''# 6 — Fetch history and train next-day models against persistence.
LATITUDE, LONGITUDE = 30.3398, 76.3869
cli("fetch-weather", "--latitude", LATITUDE, "--longitude", LONGITUDE,
    "--start", "2018-01-01", "--end", "2025-12-31", "--out", "data/weather.csv")
cli("train-weather", "--csv", "data/weather.csv", "--out", "artifacts/weather")
''')
md('## Iteration 7 — Final mixed-model engine\nIndependent models feed an explicit evidence policy. Missing evidence remains missing. Replace the paths below with a real leaf, pest photo and compatible sensor file for a complete assessment.')
code('''# 7 — Check artifacts and generate an honest report using available inputs.
from farm.engine import FarmAssistant
assistant = FarmAssistant(iteration=7)
display(assistant.readiness())
LEAF_PHOTO = None  # e.g. "data/demo/tomato.jpg"
PEST_PHOTO = None  # e.g. "data/demo/pest.jpg"
SENSORS = None     # soil_moisture, temperature_c, humidity_pct dictionary
SOIL_UNIT = None   # exact trained schema unit
report = assistant.assess(leaf=LEAF_PHOTO, pest=PEST_PHOTO, sensors=SENSORS,
                          soil_unit=SOIL_UNIT, weather_history="data/weather.csv")
display(report)
''')
md('## Iteration 8 — Interactive dashboard\nLaunch in a terminal with `python -m streamlit run app.py`, or run this cell. Open the local URL printed by Streamlit. Stop the notebook-launched server with the following cell when finished.')
code('''# 8 — Start the local dashboard.
dashboard = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT)
print("Dashboard process:", dashboard.pid)
''')
code('''# 8 — Optional: stop the dashboard that this notebook started.
# dashboard.terminate()
''')
md('## Iteration 9 — Frozen test evaluation\nRun after architecture, thresholds and calibration are final. Do not tune using these results. Add a separately mapped PlantDoc field-domain evaluation and target-machine latency measurements as described in README.')
code('''# 9 — Measure held-out task performance.
cli("evaluate-image", "--artifact", "artifacts/disease_ensemble.json", "--manifest", "data/disease.csv",
    "--out", "artifacts/disease_final_test.json", "--device", "cuda")
cli("evaluate-image", "--artifact", "artifacts/nutrient", "--manifest", "data/nutrient.csv",
    "--out", "artifacts/nutrient/test.json", "--device", "cuda")
cli("evaluate-pests", "--artifact", "artifacts/pest", "--data", "data/pests_yolo/data.yaml", "--device", "0")
cli("evaluate-irrigation")
cli("evaluate-weather")
run("-m", "unittest", "discover", "-s", "tests", "-v")
with open("artifacts/environment-lock.txt", "w", encoding="utf-8") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Smart Farming','language':'python','name':'smart-farming'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'iteration-cell-{i:02d}'
(ROOT/'Project_Iterations.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
print('Created notebook with',len(cells),'cells')
