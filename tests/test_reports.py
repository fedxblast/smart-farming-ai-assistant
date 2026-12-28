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
