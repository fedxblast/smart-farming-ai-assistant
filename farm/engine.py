"""Explicit multimodal decision policy; no invented trained fusion model."""

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from .common import read_json, resolve

MODULES = ("disease", "nutrient", "pest", "irrigation", "weather")


def fuse(results, policy):
    actions = []
    evidence = []
    flags = []
    severity = 0
    available = sum(v.get("status") == "ok" for v in results.values())
    d = results.get("disease", {})
    n = results.get("nutrient", {})
    p = results.get("pest", {})
    i = results.get("irrigation", {})
    w = results.get("weather", {})
    d_abnormal = d.get("status") == "ok" and "healthy" not in d.get("label", "").lower()
    n_abnormal = (
        n.get("status") == "ok" and n.get("label") == "magnesium_deficiency_like"
    )
    if d_abnormal:
        severity = max(severity, 1)
        evidence.append("Disease model flagged " + d["label"])
        actions.append(
            "Inspect this plant and nearby leaves; confirm the suspected condition with a crop-health expert."
        )
    if n_abnormal:
        severity = max(severity, 1)
        evidence.append("Magnesium-deficiency-like symptoms detected.")
        actions.append(
            "Check soil and leaf nutrient status before choosing a nutrient treatment."
        )
    elif n.get("status") == "ok" and n.get("label") == "other_stress":
        severity = max(severity, 1)
        evidence.append("Nutrient screener found other-stress-like symptoms.")
        actions.append(
            "Investigate disease, pest and environmental causes of the leaf symptoms."
        )
    if d_abnormal and n_abnormal:
        flags.append(
            "Overlapping disease and deficiency symptoms; the models do not establish co-occurrence."
        )
    if p.get("status") == "ok" and p.get("detections"):
        severity = max(severity, 1)
        evidence.append(
            f"Pest detector returned {len(p['detections'])} candidate boxes."
        )
        actions.append(
            "Inspect the detected insects and confirm their identity and crop relevance."
        )
    weather_values = {}
    if w.get("status") == "ok":
        today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        try:
            target = date.fromisoformat(w.get("target_date", ""))
        except ValueError:
            target = None
        if target in {today, today + timedelta(days=1)}:
            weather_values = w.get("values", {})
        else:
            available -= 1
            flags.append(
                "Historical or date-misaligned weather prediction is displayed for reference and excluded from current risk/irrigation decisions."
            )
    for key, threshold, label in [
        ("temperature_2m_max", "heat_c", "heat"),
        ("precipitation_sum", "heavy_rain_mm", "heavy rain"),
        ("wind_speed_10m_max", "strong_wind_kmh", "strong wind"),
    ]:
        if key in weather_values and weather_values[key] >= policy[threshold]:
            severity = 2
            evidence.append("Demonstration weather threshold exceeded: " + label)
    if w.get("status") == "ok":
        flags.append(
            "Weather alerts refer to "
            + w.get("target_date", "the predicted date")
            + "; thresholds require local validation."
        )
    if i.get("status") == "uncertain":
        actions.append(
            "Check sensor units and ranges before interpreting irrigation readings."
        )
    if i.get("status") == "ok":
        if i.get("pump_on"):
            actions.append(
                "The sensor model favors pump ON under its source controller policy; verify root-zone moisture and local irrigation needs."
            )
            if (
                weather_values.get("precipitation_sum", 0)
                >= policy["rain_irrigation_review_mm"]
            ):
                flags.append(
                    "Pump-on signal overlaps predicted rain; review irrigation timing before acting."
                )
        else:
            actions.append(
                "The sensor model favors pump OFF under its source controller policy; continue moisture monitoring."
            )
    missing = [k for k, v in results.items() if v.get("status") != "ok"]
    if any(
        results.get(k, {}).get("status") == "uncertain" for k in ("disease", "nutrient")
    ):
        actions.append(
            "Retake uncertain photographs in even light or obtain an expert assessment."
        )
    if missing:
        flags.append("Incomplete evidence: " + ", ".join(missing))
    if severity == 2:
        actions.append("Check the local forecast before scheduling field work.")
    if not actions and available < 5:
        actions.append(
            "Provide the missing inputs and trained models before interpreting this as a farm assessment."
        )
    # LOW is allowed only when all five modules have supplied evidence.
    risk = (
        "high"
        if severity == 2
        else "medium"
        if severity == 1
        else "low"
        if available == 5
        else "unknown"
    )
    return {
        "risk": risk,
        "risk_meaning": "Heuristic screening priority; not a probability of crop damage.",
        "coverage": {"assessed": available, "total": 5},
        "evidence": evidence,
        "flags": flags,
        "actions": list(dict.fromkeys(actions)),
        "policy_version": policy["version"],
    }


class FarmAssistant:
    def __init__(self, config="config/app.json"):
        self.config = read_json(resolve(config))
        self.cache = {}

    def artifact(self, name):
        models = self.config["models"]
        if name == "disease":
            ensemble = resolve(models["disease_ensemble"])
            return ensemble
        return resolve(models[name])

    def readiness(self):
        out = {}
        for name in MODULES:
            p = self.artifact(name)
            if name == "disease":
                if not p.is_file():
                    out[name] = "unavailable"
                    continue
                try:
                    spec = read_json(p)
                    if (
                        len(spec["members"]) != 2
                        or len(set(spec["members"])) != 2
                        or not 0 < spec["weight"] < 1
                    ):
                        raise ValueError("Two active ensemble members required")
                    out[name] = (
                        "present"
                        if all(
                            (p.parent / m / "weights.pt").is_file()
                            and (p.parent / m / "metadata.json").is_file()
                            for m in spec["members"]
                        )
                        else "unavailable"
                    )
                except Exception:
                    out[name] = "invalid"
            else:
                weights = (
                    "weights.pt"
                    if name in {"disease", "nutrient"}
                    else "best.pt"
                    if name == "pest"
                    else "model.joblib"
                    if name == "irrigation"
                    else "models.joblib"
                )
                out[name] = (
                    "present"
                    if (p / "metadata.json").is_file() and (p / weights).is_file()
                    else "unavailable"
                )
        return out

    def load(self, name):
        if name not in self.cache:
            p = self.artifact(name)
            if name in {"disease", "nutrient"}:
                from .vision import EnsemblePredictor, ImagePredictor

                model = EnsemblePredictor(p) if name == "disease" else ImagePredictor(p)
                if model.meta["task"] != name:
                    raise ValueError("Checkpoint task does not match this module.")
            elif name == "pest":
                from .pests import PestPredictor

                model = PestPredictor(p)
            elif name == "irrigation":
                from .tabular import IrrigationPredictor

                model = IrrigationPredictor(p)
            else:
                from .weather import WeatherPredictor

                model = WeatherPredictor(p)
            self.cache[name] = model
        return self.cache[name]

    def assess(
        self,
        leaf=None,
        pest=None,
        sensors=None,
        soil_unit=None,
        weather_history=None,
        crop="tomato",
    ):
        if crop.lower() != "tomato":
            raise ValueError("This version supports tomato only.")
        readiness = self.readiness()
        results = {}
        supplied = {
            "disease": leaf,
            "nutrient": leaf,
            "pest": pest,
            "irrigation": sensors,
            "weather": weather_history,
        }
        for name, status in readiness.items():
            if status != "present":
                results[name] = {
                    "status": status,
                    "reason": "The trained model files are missing or incomplete.",
                }
                continue
            if supplied[name] is None:
                results[name] = {
                    "status": "missing_input",
                    "reason": "No input supplied.",
                }
                continue
            try:
                model = self.load(name)
                results[name] = (
                    model.predict(sensors, soil_unit)
                    if name == "irrigation"
                    else model.predict(supplied[name])
                )
            except Exception as e:
                results[name] = {"status": "error", "reason": str(e)}
        return {
            "created_at": datetime.now(UTC).isoformat(),
            "crop": crop,
            "modules": results,
            "policy": self.config["policy"],
            "summary": fuse(results, self.config["policy"]),
        }


def save_report(report, database):
    path = resolve(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, report TEXT NOT NULL)"
        )
        cursor = con.execute(
            "INSERT INTO reports (created_at,report) VALUES (?,?)",
            (report["created_at"], json.dumps(report, allow_nan=False)),
        )
        return cursor.lastrowid


def report_history(database, limit=20):
    path = resolve(database)
    if not path.exists():
        return []
    with sqlite3.connect(path) as con:
        return [
            {"id": r[0], **json.loads(r[1])}
            for r in con.execute(
                "SELECT id,report FROM reports ORDER BY id DESC LIMIT ?", (int(limit),)
            )
        ]
