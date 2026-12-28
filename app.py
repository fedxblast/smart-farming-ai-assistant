"""Run with python -m streamlit run app.py"""

import json
import tempfile
import threading
import os

os.environ["OMP_NUM_THREADS"] = "2"
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageOps

from farm.common import ROOT, ensure_models
from farm.engine import FarmAssistant
from farm.advice import GUIDE
from farm.engine import fuse
from farm.report import NAMES, PALETTE, render, sample

st.set_page_config(page_title="Tomato · Farm reports", page_icon="🌱", layout="wide")


@st.cache_resource
def assistant_for(stamp):
    ensure_models()
    return FarmAssistant(), threading.RLock()


stamp = tuple(
    (str(p), p.stat().st_mtime_ns) for p in (ROOT / "artifacts").rglob("metadata.json")
)
assistant, lock = assistant_for(
    stamp + ((ROOT / "config/app.json").stat().st_mtime_ns,)
)
base_css = (ROOT / "report.css").read_text()
css = st.session_state.get("design_css", base_css)
editor = components.declare_component("farm_editor", path=str(ROOT / "editor"))
saved = st.session_state.setdefault("saved", [])
st.sidebar.title("Farm reports")


def navigate(page):
    st.session_state["workspace"] = page


def show_report(result, leaf=None, pest=None):
    st.session_state["report"] = result
    st.session_state["images"] = (leaf, pest)
    st.session_state["open_report"] = True
    st.rerun()


if st.session_state.pop("open_report", False):
    navigate("Report")
view = st.sidebar.radio(
    "Workspace",
    ["Report studio", "New assessment", "Report", "Saved reports", "CSS editor"],
    key="workspace",
)
st.sidebar.divider()
st.sidebar.subheader("Report design")
title = st.sidebar.text_input("Report title", "Tomato field report", max_chars=80)
theme = st.sidebar.selectbox("Colour", list(PALETTE))
first = (
    st.sidebar.radio("Show first", ["Next steps", "Findings"], horizontal=True)
    == "Next steps"
)
detail = st.sidebar.toggle("Explain each finding", True)
scores = st.sidebar.toggle("Show confidence bars", True)
st.sidebar.caption(
    "Design settings apply to this session. Keep warnings visible when editing CSS."
)
with st.sidebar.expander("Model availability"):
    for k, v in assistant.readiness().items():
        st.write(NAMES[k] + " · " + v)
    st.caption("File check only. Inference requires the model dependencies.")


def attribution(image):
    with lock:
        return assistant.load("disease").gradcam(image)


report = None
if view == "CSS editor":
    st.title("CSS editor")
    st.caption(
        "Edit the report on the left. Apply your layout to previews and printable reports for this session."
    )
    demo = st.session_state.get("report") or sample(assistant.config["policy"])
    html = render(demo, title, theme, detail, scores, first, demo.get("notes", ""))
    result = editor(base=base_css, current=css, report=html, key="report_design")
    if isinstance(result, str) and "<" not in result and len(result) <= 100000:
        st.session_state["design_css"] = result
    st.stop()
elif view == "Report studio":
    st.title("Report studio")
    st.caption(
        "Explore a simulated assessment. Change the inputs below or edit the design in the sidebar."
    )
    a, b, c, d = st.columns(4)
    rain = a.slider("Rainfall (mm)", 0, 50, 12)
    heat = b.slider("High (°C)", 15, 46, 31)
    pump = c.toggle("Pump signal on", True)
    leaf_present = d.toggle("Leaf photo supplied", True)
    report = sample(assistant.config["policy"], rain, heat, pump, leaf_present)
    if leaf_present:
        left, right = st.columns(2)
        choice = left.selectbox(
            "Simulated leaf classification",
            list(GUIDE),
            index=1,
            format_func=lambda k: GUIDE[k][0],
        )
        nutrient = right.selectbox(
            "Simulated nutrient classification",
            ["magnesium_deficiency_like", "other_stress", "healthy"],
            format_func=lambda k: k.replace("_", " ").capitalize(),
        )
        report["modules"]["disease"]["label"] = "Tomato___" + choice
        report["modules"]["nutrient"]["label"] = nutrient
    if not st.checkbox("Simulate pest detections", True):
        report["modules"]["pest"]["detections"] = []
    report["summary"] = fuse(report["modules"], assistant.config["policy"])
elif view == "New assessment":
    st.title("New assessment")
    st.caption(
        "Add any available evidence. A leaf photo supports both disease and nutrient screening."
    )
    if st.button("Test all five models"):
        from farm.common import read_json

        photo = Image.new("RGB", (320, 320), "green")
        with (
            st.spinner(
                "Running five checks on synthetic inputs and historical weather…"
            ),
            lock,
        ):
            test = assistant.assess(
                leaf=photo,
                pest=photo,
                sensors=dict(soil_moisture=545, temperature_c=27, humidity_pct=65),
                soil_unit=read_json(assistant.artifact("irrigation") / "metadata.json")[
                    "soil_unit"
                ],
                weather_history=ROOT / "data/examples/patiala_history.csv",
            )
        test["sample"] = True
        show_report(test)
    st.caption(
        "The test uses a plain green image, simulated sensor values and historical Patiala weather. Use your own inputs below for an assessment."
    )
    left, right = st.columns(2)
    with left:
        leaf_file = st.file_uploader(
            "Tomato leaf photograph", type=["png", "jpg", "jpeg"]
        )
        pest_file = st.file_uploader(
            "Pest close-up (optional)", type=["png", "jpg", "jpeg"]
        )
        leaf = None
        pest = None
        for file, label in [(leaf_file, "leaf"), (pest_file, "pest")]:
            if file:
                try:
                    im = Image.open(file)
                    if im.width * im.height > 20000000:
                        raise ValueError("Photo too large")
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.load()
                    if label == "leaf":
                        leaf = im
                    else:
                        pest = im
                    st.image(im, caption=label.title(), width=320)
                except Exception:
                    st.error(f"Could not decode the {label} photograph.")
    with right:
        use_sensors = st.checkbox("Include soil and air sensor readings")
        soil = st.number_input(
            "Soil sensor reading", value=0.0, disabled=not use_sensors
        )
        unit = st.text_input(
            "Soil sensor unit / calibration ID",
            placeholder="Exact unit saved with the trained irrigation model",
            disabled=not use_sensors,
        )
        temp = st.number_input(
            "Air temperature (°C)", value=25.0, disabled=not use_sensors
        )
        humidity = st.number_input(
            "Relative humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            disabled=not use_sensors,
        )
        weather_file = st.file_uploader(
            "Daily weather CSV (at least seven completed days)", type=["csv"]
        )
        weather_confirm = st.checkbox(
            "This weather history is for Patiala", disabled=weather_file is None
        )
        st.caption(
            "Weather columns: time, temperature_2m_max (°C), precipitation_sum (mm), wind_speed_10m_max (km/h). The predicted date follows the last CSV row."
        )
        use_example = st.checkbox(
            "Use included Patiala weather example",
            value=False,
            disabled=weather_file is not None,
        )
    if st.button("Create farm report", type="primary"):
        if (
            leaf is None
            and pest is None
            and not (use_sensors or weather_file or use_example)
        ):
            st.warning("Add a photo, sensor readings or weather data to begin.")
            st.stop()
        sensors = (
            {"soil_moisture": soil, "temperature_c": temp, "humidity_pct": humidity}
            if use_sensors
            else None
        )
        history = None
        try:
            with lock, tempfile.TemporaryDirectory() as tmp:
                if weather_file:
                    if not weather_confirm:
                        st.error(
                            "Confirm the weather history location before using this model."
                        )
                        st.stop()
                    history = Path(tmp) / "history.csv"
                    history.write_bytes(weather_file.getvalue())
                elif use_example:
                    example = ROOT / "data/examples/patiala_history.csv"
                    if not example.exists():
                        st.error("The example weather history is unavailable.")
                        st.stop()
                    history = example
                report = assistant.assess(
                    leaf=leaf,
                    pest=pest,
                    sensors=sensors,
                    soil_unit=unit,
                    weather_history=history,
                )
            show_report(report, leaf, pest)
        except Exception as e:
            st.error(str(e))
    if st.session_state.get("report"):
        st.button("View latest report", on_click=navigate, args=("Report",))
elif view == "Report":
    st.title("Assessment report")
    report = st.session_state.get("report")
    if not report:
        st.info("Your report will open here after you run an assessment.")
        st.button(
            "Start an assessment",
            type="primary",
            on_click=navigate,
            args=("New assessment",),
        )
        st.stop()
    st.caption(
        "Latest assessment in this session. Save a copy to history before replacing it with a new assessment."
    )
    if report.get("sample"):
        count = sum(
            v["status"] in ("ok", "uncertain") for v in report["modules"].values()
        )
        st.info(
            f"{count}/5 models ran. Uncertain classifications are expected on a plain green image. Historical weather is excluded from current decisions."
        )
else:
    st.title("Saved reports")
    history = saved
    st.caption(
        "Reports are private to this browser session. Download them before refreshing or leaving."
    )
    if not history:
        st.info("No saved reports yet. Create an assessment and save it here.")
    else:
        report = st.selectbox(
            "Recent assessments",
            history,
            format_func=lambda r: (
                f"#{r['id']} · {r['created_at'][:10]} · {r.get('title', 'Tomato field report')}"
            ),
        )
        st.caption(
            "Results reflect the date of assessment. Export with the current design settings."
        )
        if title == "Tomato field report":
            title = report.get("title", title)

if report:
    key = (
        "studio"
        if view == "Report studio"
        else view + str(report.get("id", "")) + report["created_at"]
    )
    notes = st.text_area(
        "Field notes (optional)",
        report.get("notes", ""),
        key="notes" + key,
        max_chars=1500,
        placeholder="Plot name, observations or follow-up date…",
    )
    if view == "Report":
        report["notes"] = notes
    title = title.strip() or "Tomato field report"
    display = {
        k: report[k]
        for k in ("created_at", "crop", "modules", "summary", "sample", "policy", "id")
        if k in report
    }
    display.update(title=title, notes=notes)
    body = render(display, title, theme, detail, scores, first, notes)
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\';style-src \'unsafe-inline\'"><title>Farm report</title><style>body{max-width:950px;margin:20px auto;padding:0 10px}'
        + css
        + "</style><body>"
        + body
        + "</body></html>"
    )
    a, b, c = st.columns(3)
    stem = "sample_report" if report.get("sample") else "farm_report"
    a.download_button(
        "Download printable report", page, stem + ".html", "text/html", type="primary"
    )
    b.download_button(
        "Download data",
        json.dumps(display, indent=2),
        stem + ".json",
        "application/json",
    )
    if view == "Report" and c.button("Save to history"):
        ident = saved[0]["id"] + 1 if saved else 1
        saved.insert(0, dict(display, id=ident))
        del saved[20:]
        st.success(f"Saved report #{ident}.")
    st.caption(
        "Open the downloaded HTML in your browser and choose Print → Save as PDF."
    )
    if css == base_css:
        st.html("<style>" + css + "</style>" + body)
    else:
        components.html(page, height=980, scrolling=True)
    if view == "Report":
        a, b = st.columns(2)
        a.button("New assessment", on_click=navigate, args=("New assessment",))
        b.button("Edit report CSS", on_click=navigate, args=("CSS editor",))
        leaf, pest = st.session_state["images"]
        for k, r in report["modules"].items():
            if r.get("status") == "error":
                st.warning(f"{NAMES[k]} · {r['reason']}")
            if r.get("probabilities"):
                with st.expander(NAMES[k] + " · top model scores"):
                    import pandas as pd

                    st.bar_chart(pd.Series(r["probabilities"]).nlargest(5))
            if r.get("detections") and pest is not None:
                annotated = pest.copy()
                draw = ImageDraw.Draw(annotated)
                for box in r["detections"]:
                    draw.rectangle(box["xyxy"], outline="red", width=3)
                    draw.text(tuple(box["xyxy"][:2]), box["label"], fill="red")
                st.image(annotated, caption="Candidate pest locations")
                st.dataframe(r["detections"])
        if (
            leaf is not None
            and report["modules"]["disease"]["status"] in {"ok", "uncertain"}
            and st.button("Show disease attribution")
        ):
            try:
                st.image(
                    attribution(leaf),
                    caption="MobileNetV3 attention for its own top class. This is not a lesion boundary.",
                )
            except Exception as e:
                st.error(str(e))
