"""Class-specific scouting guidance. Signs are questions to check in the field."""

UMN = "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/"
GUIDE = {
    "Bacterial_spot": (
        "Bacterial spot",
        "Small dark marks on foliage and rough spots on fruit can point to the same problem.",
        "Check the fruit as well as the leaves for scabby spots. Photograph both and wait until the foliage is dry before handling more plants.",
        UMN + "disease-and-insect-management/bacterial-spot-of-tomato-and-pepper",
    ),
    "Early_blight": (
        "Early blight",
        "Older leaves often show the first brown spots. Rings within a spot help distinguish this pattern from other leaf spots.",
        "Start with the lowest leaves. Look for brown spots with concentric rings and photograph one close up. Check the next row of leaves for similar marks.",
        UMN + "disease-management/early-blight-in-tomato-and-potato",
    ),
    "Late_blight": (
        "Late blight",
        "This condition can spread quickly. Large irregular patches that expand rapidly warrant prompt review.",
        "Today, photograph the edges of any spreading dark patches and inspect stems and nearby plants. Contact a local plant clinic today if you see rapid spread.",
        UMN + "disease-management/late-blight",
    ),
    "Leaf_Mold": (
        "Leaf mold",
        "Humidity can favour this problem, especially under cover. The two sides of the leaf can look very different.",
        "Turn over a leaf with yellow patches and look for olive-coloured growth underneath. If growing under cover, check ventilation and condensation.",
        "https://extension.psu.edu/managing-leaf-mold-in-high-tunnels",
    ),
    "Septoria_leaf_spot": (
        "Septoria leaf spot",
        "Small pale-centred spots with dark edges on older leaves are useful clues.",
        "Use a hand lens on lower leaves to look for tiny black dots inside grey spots. Photograph the centres and check for soil splash.",
        "https://extension.umd.edu/resource/septoria-leaf-spot-tomatoes",
    ),
    "Spider_mites Two-spotted_spider_mite": (
        "Two-spotted spider mites",
        "Fine pale speckling can result from feeding. The mites themselves are easy to miss in a full-leaf image.",
        "Use a magnifier beneath speckled leaves to look for moving mites or fine webbing. Take a close-up of the underside.",
        "https://ipm.ucanr.edu/home-and-landscape/spider-mites/",
    ),
    "Target_Spot": (
        "Target spot",
        "Target spot and early blight can look alike. Fruit symptoms give an adviser additional evidence.",
        "Look for expanding dark brown spots on fruit as well as leaf lesions. Photograph both for comparison before selecting a treatment.",
        "https://edis.ifas.ufl.edu/publication/HS131/pdf#page=5",
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Tomato yellow leaf curl virus",
        "Yellow, curled new growth and stunting can occur together. Whiteflies can spread this virus.",
        "Compare the youngest leaves with a nearby plant. Check the undersides for whiteflies and ask a local adviser to confirm the suspected virus.",
        "https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/",
    ),
    "Tomato_mosaic_virus": (
        "Tomato mosaic virus",
        "Light and dark mottling can resemble other viral problems. Handling plants can transfer the virus.",
        "Photograph mottled new leaves and the whole plant. Clean hands and tools before touching other plants and request confirmation.",
        UMN + "disease-management/tomato-viruses",
    ),
    "healthy": (
        "Healthy",
        "The photo resembles healthy leaves in the model. A single image cannot cover the entire plant.",
        "Keep this photo as a reference. Compare new growth and lower leaves on your next inspection.",
        "",
    ),
}
MG = "https://veggiescout.mgcafe.uky.edu/interveinal-chlorosis"


def profile(label):
    return GUIDE.get(
        label.removeprefix("Tomato___"),
        (
            "Unrecognised leaf pattern",
            "This class has no verified guidance.",
            "Request a local review before acting.",
            "",
        ),
    )


def advice(results, weather, policy):
    d, n, p, i, w = (
        results.get(k, {})
        for k in ("disease", "nutrient", "pest", "irrigation", "weather")
    )
    steps = []
    leaf = d.get("status") == "ok"
    name, reason, action, url = (
        profile(d.get("label", "")) if leaf else ("", "", "", "")
    )
    nutrient = n.get("label") if n.get("status") == "ok" else None
    boxes = p.get("detections", []) if p.get("status") == "ok" else []
    rain = weather.get("precipitation_sum", 0)
    wet = rain >= policy["rain_irrigation_review_mm"]
    if leaf and name != "Healthy":
        steps.append(f"Possible {name.lower()}. {action}")
    if nutrient == "magnesium_deficiency_like":
        lead = (
            "Compare the two signals before treating."
            if leaf and name != "Healthy"
            else "Check older leaves for magnesium stress."
        )
        steps.append(
            lead
            + " Look for yellowing between green veins on older leaves. Ask for a soil or tissue test before adding magnesium."
        )
    elif nutrient == "other_stress":
        steps.append(
            "The nutrient check found general stress. Compare affected and unaffected plants for uneven watering, root-zone moisture and pest damage before changing fertiliser."
        )
    if leaf and name == "Healthy":
        if boxes or nutrient in ("other_stress", "magnesium_deficiency_like"):
            steps.append(
                "The leaf classifier returned healthy, but another check flagged a concern. Photograph the affected area separately and compare it with the original leaf."
            )
        else:
            steps.append(action)
    if boxes:
        count = len(boxes)
        steps.append(
            f"Inspect the {count} highlighted "
            + ("region" if count == 1 else "regions")
            + " in the pest photo. Check each location on the plant and confirm the organism before choosing a control. Overlapping boxes may show the same pest."
        )
    elif p.get("status") == "ok" and name in (
        "Two-spotted spider mites",
        "Tomato yellow leaf curl virus",
    ):
        steps.append(
            "The detector found no pest boxes. A negative close-up cannot rule out small pests on other leaves."
        )
    uncertain = [
        label
        for label, r in [("leaf health", d), ("nutrient stress", n)]
        if r.get("status") == "uncertain"
    ]
    if uncertain:
        steps.append(
            "The "
            + " and ".join(uncertain)
            + " result was inconclusive. Retake the leaf photo in even light with the whole leaf in focus. Include a close-up for an adviser if symptoms persist."
        )
    if d.get("status") == "missing_input":
        steps.append(
            "Upload a clear tomato leaf photo to check both disease and nutrient stress."
        )
    if wet and name in ("Early blight", "Septoria leaf spot", "Bacterial spot"):
        steps.append(
            f"With {rain:g} mm of rain forecast, check lower leaves again after the rain for new spots. If watering is needed, direct water to the soil to limit splash."
        )
    if i.get("status") == "uncertain":
        steps.append(
            "Verify the soil sensor calibration and reading range before using the pump prediction."
        )
    if i.get("status") == "ok":
        if i.get("pump_on"):
            if wet:
                steps.append(
                    f"Before switching the pump on, check when the forecast {rain:g} mm may arrive. Recheck root-zone moisture after any rain before deciding whether more water is needed."
                )
            else:
                steps.append(
                    "The sensor model favours pump ON. Check root-zone moisture and "
                    + (
                        "local rain timing"
                        if weather
                        else "a current local forecast, since this assessment lacks one"
                    )
                    + " before watering."
                )
        else:
            steps.append(
                "The sensor model favours pump OFF. Recheck moisture near the roots "
                + (
                    "after the forecast rain."
                    if wet
                    else "if plants wilt or the soil dries."
                )
            )
    for k, limit, unit, task in [
        (
            "temperature_2m_max",
            "heat_c",
            "°C",
            "check for wilting and compare soil moisture across the plot",
        ),
        (
            "precipitation_sum",
            "heavy_rain_mm",
            "mm of rain",
            "check drainage and inspect low areas for standing water",
        ),
        (
            "wind_speed_10m_max",
            "strong_wind_kmh",
            "km/h wind",
            "check stakes and ties before the wind picks up",
        ),
    ]:
        if weather.get(k, -1) >= policy[limit]:
            steps.append(
                f"The forecast for {w['target_date']} reaches {weather[k]:g} {unit}. Confirm locally and {task}."
            )
    if not steps:
        steps.append(
            "Add a clear leaf photo or calibrated sensor readings to get a crop-specific action plan."
            if not leaf
            else action
        )
    insights = []
    if leaf:
        if name == "Healthy":
            insights.append(
                "The leaf classifier found no disease pattern in this photo."
            )
        else:
            insights.append(f"The closest leaf match is {name.lower()}.")
    elif d.get("status") == "uncertain":
        insights.append("The photo did not give a reliable leaf classification.")
    if nutrient == "magnesium_deficiency_like":
        insights.append(
            "The nutrient check also suggests magnesium stress."
            if leaf and name != "Healthy"
            else "The nutrient check suggests magnesium stress."
        )
    elif nutrient == "other_stress":
        insights.append(
            "The nutrient check suggests stress without identifying its cause."
        )
    if boxes:
        insights.append(
            f"The pest photo has {len(boxes)} "
            + ("area" if len(boxes) == 1 else "areas")
            + " to inspect."
        )
    if leaf and name == "Late blight":
        insights.append("Check for rapid spread today.")
    elif wet and i.get("status") == "ok" and i.get("pump_on"):
        insights.append(
            f"The pump signal needs review because {rain:g} mm of rain is forecast."
        )
    return steps, " ".join(insights)
