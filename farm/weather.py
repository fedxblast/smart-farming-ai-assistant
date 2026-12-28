from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import read_json

VARIABLES = ["temperature_2m_max", "precipitation_sum", "wind_speed_10m_max"]


def daily_frame(path):
    df = pd.read_csv(path)
    required = {"time", *VARIABLES}
    if not required.issubset(df):
        raise ValueError(f"Weather CSV requires {sorted(required)}.")
    df["time"] = pd.to_datetime(df.time, errors="raise")
    df = df.sort_values("time").reset_index(drop=True)
    if (
        df.time.duplicated().any()
        or not (df.time.diff().dropna() == pd.Timedelta(days=1)).all()
    ):
        raise ValueError("Weather rows must be unique consecutive days.")
    for v in VARIABLES:
        df[v] = pd.to_numeric(df[v], errors="raise")
    if not np.isfinite(df[VARIABLES]).all().all():
        raise ValueError(
            "Missing/nonfinite weather values must be resolved explicitly."
        )
    if (df.precipitation_sum < 0).any() or (df.wind_speed_10m_max < 0).any():
        raise ValueError("Rain and wind cannot be negative.")
    return df


def supervised(df):
    """Row t contains completed daily values t..t-6; target is t+1."""
    features = pd.DataFrame(index=df.index)
    for v in VARIABLES:
        for lag in range(7):
            features[f"{v}_lag{lag}"] = df[v].shift(lag)
    target_day = df.time + pd.Timedelta(days=1)
    features["doy_sin"] = np.sin(2 * np.pi * target_day.dt.dayofyear / 365.25)
    features["doy_cos"] = np.cos(2 * np.pi * target_day.dt.dayofyear / 365.25)
    targets = df[VARIABLES].shift(-1)
    valid = features.notna().all(axis=1) & targets.notna().all(axis=1)
    return features[valid], targets[valid], target_day[valid]


class WeatherPredictor:
    def __init__(self, directory):
        p = Path(directory)
        self.meta = read_json(p / "metadata.json")
        self.models = joblib.load(p / "models.joblib")
        if not self.meta.get("training_completed"):
            raise ValueError("Weather model is not trained.")

    def predict(self, history):
        provenance = Path(history).with_suffix(".source.json")
        if provenance.exists():
            supplied = read_json(provenance)
            trained = self.meta.get("source", {})
            for key in ["latitude", "longitude"]:
                if (
                    key in supplied
                    and key in trained
                    and abs(supplied[key] - trained[key]) > 0.01
                ):
                    raise ValueError(
                        "Weather history location does not match the training location."
                    )
        df = daily_frame(history)
        if len(df) < 7:
            raise ValueError("Need seven completed days of history.")
        # Append a dummy target row only to reuse causal feature construction.
        future = df.iloc[-1:].copy()
        future["time"] = future.time + pd.Timedelta(days=1)
        padded = pd.concat([df, future], ignore_index=True)
        x, _, dates = supervised(padded)
        last = x.iloc[[-1]][self.meta["features"]]
        values = {
            v: float(self.models[v].predict(last)[0])
            if self.meta["selected"][v] == "random_forest"
            else float(last[f"{v}_lag0"].iloc[0])
            for v in VARIABLES
        }
        return {
            "status": "ok",
            "target_date": str(dates.iloc[-1].date()),
            "values": values,
            "units": {
                "temperature_2m_max": "°C",
                "precipitation_sum": "mm/day",
                "wind_speed_10m_max": "km/h",
            },
            "model": self.meta["model"],
            "source": self.meta["source"],
            "note": "Next day after uploaded history; not necessarily tomorrow. Use only at the trained location.",
        }
