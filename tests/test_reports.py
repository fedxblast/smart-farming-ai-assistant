import unittest

from farm.engine import FarmAssistant, fuse
from farm.report import render, sample


class Reports(unittest.TestCase):
    def setUp(self):
        self.policy = FarmAssistant().config["policy"]

    def test_report(self):
        r = sample(self.policy)
        self.assertIn("Review watering", render(r))
        self.assertIn("One photo", render(r))
        self.assertNotIn("Review watering", render(sample(self.policy, 4)))
        self.assertIn("High priority", render(sample(self.policy, 25)))
        self.assertIn("High priority", render(sample(self.policy, 0, 35)))
        self.assertIn("3/5", render(sample(self.policy, leaf=False)))
        self.assertNotIn("<script>", render(r, notes="<script>"))

    def test_old_weather(self):
        m = sample(self.policy)["modules"]
        for k in ("disease", "nutrient"):
            m[k]["label"] = "healthy"
        m["pest"]["detections"] = []
        self.assertEqual(fuse(m, self.policy)["risk"], "low")
        m["weather"]["target_date"] = "2000-02-01"
        s = fuse(m, self.policy)
        self.assertEqual(s["risk"], "unknown")
        self.assertEqual(s["coverage"]["assessed"], 4)

    def test_required_ensemble(self):
        from farm.common import ensure_models

        ensure_models()
        app = FarmAssistant()
        self.assertEqual(len(app.config["models"]), 5)
        self.assertEqual(set(app.readiness().values()), {"present"})
        app.config["models"]["disease_ensemble"] = "missing.json"
        self.assertEqual(app.readiness()["disease"], "unavailable")
        self.assertEqual(app.assess()["modules"]["disease"]["status"], "unavailable")

    def test_studio(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py").run()
        self.assertFalse(app.exception)
        app.slider[0].set_value(30).run()
        self.assertIn("High priority", app.get("html")[0].proto.body)
        app.sidebar.selectbox[0].set_value("Clay").run()
        self.assertIn("#884332", app.get("html")[0].proto.body)
        for page in ["New assessment", "Saved reports"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception)

    def test_report_page(self):
        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch

        a = AppTest.from_file("app.py", default_timeout=20).run()
        a.sidebar.radio[0].set_value("Report").run()
        a.button[0].click().run()
        self.assertEqual(a.sidebar.radio[0].value, "New assessment")
        with patch.object(
            FarmAssistant, "assess", return_value=sample(self.policy)
        ) as assess:
            a.button[0].click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.sidebar.radio[0].value, "Report")
            self.assertEqual(len(a.get("download_button")), 2)
            a.text_area[0].set_value("Plot A").run()
            next(b for b in a.button if b.label == "Save to history").click().run()
            self.assertEqual(a.session_state["saved"][0]["notes"], "Plot A")
            a.sidebar.radio[0].set_value("New assessment").run()
            next(b for b in a.button if b.label == "Create farm report").click().run()
            a.sidebar.radio[0].set_value("Report").run()
            self.assertEqual(a.text_area[0].value, "Plot A")
            self.assertEqual(assess.call_count, 1)

    def test_every_class(self):
        from farm.common import ROOT, read_json
        from farm.advice import GUIDE

        labels = read_json(ROOT / "artifacts/disease_ensemble.json")["labels"]
        self.assertEqual(set(GUIDE), {x.removeprefix("Tomato___") for x in labels})
        actions = set()
        for label in labels:
            r = sample(self.policy)
            m = r["modules"]
            m["disease"]["label"] = label
            m["nutrient"]["label"] = "healthy"
            m["pest"]["detections"] = []
            s = r["summary"] = fuse(m, self.policy)
            actions.add(s["actions"][0])
            self.assertIn(s["insight"], render(r))
            self.assertIn(s["actions"][0], render(r))
        self.assertEqual(len(actions), 10)

    def test_conditional_advice(self):
        m = sample(self.policy)["modules"]

        def plan():
            return " ".join(fuse(m, self.policy)["actions"])

        self.assertIn("concentric rings", plan())
        self.assertIn("after the rain", plan())
        m["weather"]["target_date"] = "2000-01-01"
        self.assertNotIn("after the rain", plan())
        m["disease"]["status"] = "uncertain"
        self.assertNotIn("concentric rings", plan())
        self.assertIn("inconclusive", plan())
        m["disease"].update(status="ok", label="Tomato___healthy")
        self.assertIn("another check", plan())
        self.assertIn("magnesium", plan())
        m["nutrient"]["label"] = "other_stress"
        self.assertIn("general stress", plan())
        self.assertNotIn("magnesium", plan())
