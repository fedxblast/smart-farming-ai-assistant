from pathlib import Path

import joblib
import pandas as pd

from .common import finite_number, read_json

FEATURES = ["soil_moisture", "temperature_c", "humidity_pct"]


class IrrigationPredictor:
    def __init__(self, directory):
        p = Path(directory)
        self.meta = read_json(p / "metadata.json")
        if not self.meta.get("training_completed"):
            raise ValueError("Irrigation model is not trained.")
        self.model = joblib.load(p / "model.joblib")

    def predict(self, values, soil_unit):
        if soil_unit != self.meta["soil_unit"]:
            raise ValueError(
                f"Sensor units mismatch: model expects {self.meta['soil_unit']!r}."
            )
        if any(values.get(k) is None for k in FEATURES):
            return {
                "status": "missing_input",
                "reason": "Supply soil, temperature and humidity.",
            }
        x = {k: finite_number(values[k], k) for k in FEATURES}
        finite_number(x["humidity_pct"], "humidity_pct", 0, 100)
        outside = [
            k
            for k, v in x.items()
            if not self.meta["ranges"][k][0] <= v <= self.meta["ranges"][k][1]
        ]
        if outside:
            return {
                "status": "uncertain",
                "reason": "Outside training ranges: " + ", ".join(outside),
            }
        p = float(self.model.predict_proba(pd.DataFrame([x]))[0, 1])
        return {
            "status": "ok",
            "pump_on_probability": p,
            "pump_on": bool(p >= self.meta["threshold"]),
            "model": self.meta["model"],
            "note": self.meta["target_meaning"],
            "soil_unit": soil_unit,
        }
