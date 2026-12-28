"""Run python -m tests.smoke after installing all dependencies."""

from PIL import Image
from farm.engine import FarmAssistant
from farm.common import ensure_models

ensure_models()
from farm.common import ROOT, read_json
from farm.report import render

app = FarmAssistant()
photo = Image.new("RGB", (320, 320), "green")
report = app.assess(
    leaf=photo,
    pest=photo,
    sensors=dict(soil_moisture=545, temperature_c=27, humidity_pct=65),
    soil_unit=read_json(app.artifact("irrigation") / "metadata.json")["soil_unit"],
    weather_history=ROOT / "data/examples/patiala_history.csv",
)
for name, result in report["modules"].items():
    print(name, result["status"], result.get("reason", ""))
assert all(r["status"] in ("ok", "uncertain") for r in report["modules"].values())
assert "Outside the assessment window" in render(report)
print("Synthetic pipeline test passed. This does not measure field accuracy.")
