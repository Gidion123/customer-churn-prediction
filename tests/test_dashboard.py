"""Exercise scoring, changing contact policies and clearing stale data."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from lib import paths


class DashboardTests(TestCase):
    def test_selection_reuses_scores_until_source_changes(self):
        app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.radio[1].set_value("Use sample data").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        scores = app.session_state["churn_results"]
        self.assertEqual(len(scores), 10000)
        self.assertAlmostEqual(scores.churn_score.mean(), 0.36325005, places=6)
        self.assertEqual(app.metric[5].value, "3,001")
        app.radio[0].set_value("Score threshold").run()
        self.assertEqual(app.metric[5].value, "5,833")
        app.slider[0].set_value(0.8).run()
        app.selectbox[0].set_value("Age group").run()
        self.assertFalse(app.exception)
        self.assertTrue(scores.equals(app.session_state["churn_results"]))
        app.radio[1].set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertNotIn("churn_results", app.session_state)
        self.assertEqual(len(app.metric), 5)

    def test_upload_can_be_scored_without_observed_labels(self):
        csv = (
            b"customer_id,country,gender,age,balance,products_number,active_member\n"
            b"001, France ,female,42,0,1,1\n"
        )
        with patch("streamlit.file_uploader", side_effect=lambda *args, **kwargs: BytesIO(csv)):
            app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=60).run()
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["churn_results"].customer_id.tolist(), ["001"])
        self.assertTrue(any("binary outcome" in item.value for item in app.info))
