"""Plain-language explanations shared by the dashboard and printable report."""

from datetime import UTC, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo

from .engine import fuse
from .advice import profile, MG

IST = ZoneInfo("Asia/Kolkata")
NAMES = dict(
    disease="Disease ensemble",
    nutrient="Nutrient deficiency",
    pest="Pest inspection",
    irrigation="Irrigation",
    weather="Weather",
)
PALETTE = {"Forest": "#155343", "Indigo": "#354984", "Clay": "#884332"}


def sample(policy, rain=12, heat=31, pump=True, leaf=True):
    now = datetime.now(UTC)
    m = {
        "disease": dict(status="ok", label="Tomato___Early_blight", confidence=0.94),
        "nutrient": dict(
            status="ok", label="magnesium_deficiency_like", confidence=0.87
        ),
        "pest": dict(
            status="ok",
            detections=[
                dict(label="Candidate A", confidence=0.86),
                dict(label="Candidate B", confidence=0.79),
            ],
        ),
        "irrigation": dict(
            status="ok", pump_on=pump, pump_on_probability=0.91 if pump else 0.16
        ),
        "weather": dict(
            status="ok",
            target_date=str(now.astimezone(IST).date() + timedelta(days=1)),
            values=dict(
                temperature_2m_max=heat, precipitation_sum=rain, wind_speed_10m_max=18
            ),
        ),
    }
    if not leaf:
        for k in ("disease", "nutrient"):
            m[k] = dict(status="missing_input")
    return dict(
        sample=True,
        crop="tomato",
        created_at=now.isoformat(),
        modules=m,
        summary=fuse(m, policy),
        policy=policy,
    )


def clean(label):
    return label.replace("Tomato___", "").replace("_", " ").strip().capitalize()


def explain(k, r, stale):
    status = r["status"]
    if status != "ok":
        if status == "uncertain":
            return "Inconclusive", (
                "Check sensor ranges and calibration."
                if k == "irrigation"
                else "The prediction fell below the confidence cutoff. Retake the photo in even light."
            )
        if status == "missing_input":
            return "Awaiting input", dict(
                disease="Add a clear leaf photo.",
                nutrient="The same leaf photo supports this check.",
                pest="Add a close-up of the suspected insect.",
                irrigation="Add calibrated soil, temperature and humidity readings.",
                weather="Upload at least seven days of weather records.",
            )[k]
        return (
            "Could not assess",
            "Check model files and dependencies. This result cannot establish healthy conditions.",
        )
    if k == "disease":
        name, reason, _, _ = profile(r["label"])
        return name, reason
    if k == "nutrient":
        return clean(r["label"]), {
            "healthy": "No target stress pattern stood out. A photograph cannot measure nutrient levels.",
            "magnesium_deficiency_like": "The leaf resembles examples of magnesium stress. A soil or tissue test can help distinguish this from disease.",
        }.get(
            r["label"],
            "The image suggests stress without identifying one cause. Check growing conditions and inspect for pests.",
        )
    if k == "pest":
        n = len(r["detections"])
        return f"{n} candidate region" + ("" if n == 1 else "s"), (
            "Boxes mark areas to inspect. Multiple boxes can refer to the same insect. The detector covers general pests."
            if n
            else "No candidates crossed the detection threshold. Insects outside the frame may still be present."
        )
    if k == "irrigation":
        return (
            ("Pump on" if r["pump_on"] else "Pump off"),
            "The model predicts how the training controller would respond. Check actual root-zone moisture before acting. It cannot determine water volume.",
        )
    v = r["values"]
    return (
        f"{v['temperature_2m_max']:g} °C high · {v['precipitation_sum']:g} mm rain · {v['wind_speed_10m_max']:.1f} km/h wind",
        f"Forecast for {r['target_date']}. "
        + (
            "Outside the assessment window. Excluded from decisions."
            if stale
            else "The forecast follows the last day in the supplied records. Check local conditions before field work."
        ),
    )


def render(
    report,
    title="Tomato field report",
    theme="Forest",
    detail=True,
    scores=True,
    first=True,
    notes="",
):
    m = report["modules"]
    s = report["summary"]
    risk = s["risk"]
    n = s["coverage"]["assessed"]
    stale = any("date-misaligned" in f for f in s["flags"])
    why = {
        "unknown": "Some checks are missing. The available results cannot establish low priority.",
        "low": "All five checks returned usable results without triggering a screening alert.",
        "medium": "A crop check needs attention. The findings below indicate what to inspect.",
        "high": "A weather threshold was reached. Check the local forecast before field work.",
    }[risk]
    when = (
        datetime.fromisoformat(report["created_at"])
        .astimezone(IST)
        .strftime("%d %b %Y · %H:%M IST")
    )
    badge = "SAMPLE · SIMULATED INPUTS" if report.get("sample") else "TOMATO ASSESSMENT"
    status = {
        "unknown": "Incomplete",
        "low": "Low priority",
        "medium": "Medium priority",
        "high": "High priority",
    }[risk]
    if s.get("insight"):
        why = (why + " " if risk in ("high", "unknown") else "") + s["insight"]
    top = f"<header><small>{badge} &nbsp; / &nbsp; {when}</small><h1>{escape(title)}</h1><b>{status} &nbsp; · &nbsp; {n}/5 checks usable</b><p>{escape(why)}</p></header>"
    alerts = []
    if any("overlaps predicted rain" in f for f in s["flags"]):
        rain = m["weather"]["values"]["precipitation_sum"]
        limit = report.get("policy", {}).get("rain_irrigation_review_mm")
        alerts.append(
            f"Review watering before starting the pump. The sensor model suggests switching the pump on, but {rain:g} mm of rain is forecast."
            + (f" This reaches the {limit:g} mm review threshold." if limit else "")
            + " Check moisture and rain timing before switching on."
        )
    if any("co-occurrence" in f for f in s["flags"]):
        alerts.append(
            "One photo raised two concerns. Leaf damage and nutrient stress can look alike. These predictions do not confirm two separate problems."
        )
    if stale:
        alerts.append(
            "The weather date falls outside the assessment window. It did not affect priority or watering advice."
        )
    for f in s["evidence"]:
        if "threshold exceeded" in f:
            label = f.split(": ")[-1]
            key, unit = {
                "heat": ("heat_c", "°C"),
                "heavy rain": ("heavy_rain_mm", "mm"),
                "strong wind": ("strong_wind_kmh", "km/h"),
            }[label]
            limit = report.get("policy", {}).get(key)
            alerts.append(
                f"{label.capitalize()} reached the weather alert threshold"
                + (f" of {limit:g} {unit}." if limit else ".")
            )
    if n < 5:
        alerts.append(
            "Coverage is incomplete. Unavailable or uncertain checks cannot rule out a problem."
        )
    top += "".join(f"<aside>{escape(a)}</aside>" for a in alerts)
    cards = '<h2>What we found</h2><div class="checks">'
    for k, name in NAMES.items():
        r = m[k]
        value, reason = explain(k, r, stale)
        cards += (
            f"<section><small>{name.upper()}</small><strong>{escape(value)}</strong>"
        )
        if scores and r["status"] == "ok":
            for key, label in [
                ("confidence", "Model confidence"),
                ("pump_on_probability", "Pump-on probability"),
            ]:
                if key in r:
                    pc = 100 * r[key]
                    cards += f'<div class="track"><div style="width:{pc:.2f}%"></div></div><small>{label} {pc:.0f}%</small>'
        if detail or r["status"] != "ok" or k == "weather":
            cards += f"<p>{escape(reason)}</p>"
        cards += "</section>"
    cards += "</div>"
    actions = (
        "<h2>Next steps</h2><ol>"
        + "".join("<li>" + escape(a) + "</li>" for a in s["actions"])
        + "</ol>"
    )
    end = (
        '<h2>Field notes</h2><div style="white-space:pre-wrap">'
        + escape(notes)
        + "</div>"
        if notes.strip()
        else ""
    )
    refs = []
    d = m["disease"]
    if d["status"] == "ok":
        label, _, _, url = profile(d["label"])
        if url:
            refs.append((label, url))
    if (
        m["nutrient"]["status"] == "ok"
        and m["nutrient"]["label"] == "magnesium_deficiency_like"
    ):
        refs.append(("Magnesium symptoms", MG))
    if refs:
        end += (
            "<p>Field guides · "
            + " · ".join(
                f'<a href="{url}" target="_blank" rel="noopener noreferrer">{escape(label)}</a>'
                for label, url in refs
            )
            + "</p>"
        )
    end += "<footer>Screening priority indicates what to review first. Model scores cannot confirm a diagnosis or predict crop loss. Weather thresholds are provisional and require local validation.</footer>"
    return (
        f'<article class="farm" style="--ink:{PALETTE[theme]}">'
        + top
        + (actions + cards if first else cards + actions)
        + end
        + "</article>"
    )
