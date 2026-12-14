"""Protect the CSV contract, serialized feature schema and campaign decisions."""

import sys
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from lib import campaign, paths
from lib.churn import score_customers
from lib.customers import read_customers, validate_customers
from lib.model import load_model


class InputTests(TestCase):
    def setUp(self):
        self.frame = pd.read_csv(paths.CHURN_DATA, nrows=2)

    def test_upload_preserves_ids_and_normalizes_categories(self):
        raw = self.frame.assign(country=" france ", gender="FEMALE", customer_id=["001", "002"])
        parsed = read_customers(BytesIO(raw.to_csv(index=False).encode()))
        self.assertEqual(parsed.customer_id.tolist(), ["001", "002"])
        self.assertEqual(parsed.country.tolist(), ["France"] * 2)
        self.assertEqual(parsed.gender.tolist(), ["Female"] * 2)

    def test_missing_headers_and_empty_data(self):
        for data in [self.frame.drop(columns="balance"), self.frame.iloc[:0]]:
            with self.assertRaises(ValueError):
                validate_customers(data)
        with self.assertRaises(ValueError):
            read_customers(BytesIO(b"\xff"))

    def test_invalid_model_inputs(self):
        for field, value in [
            ("balance", np.inf),
            ("balance", -1),
            ("products_number", 5),
            ("active_member", 2),
            ("age", 17),
            ("age", 121),
            ("age", 32.5),
            ("country", "unknown"),
            ("gender", None),
        ]:
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                validate_customers(self.frame.assign(**{field: value}))


class PipelineTests(TestCase):
    def test_feature_contract_and_inference(self):
        sentinel = object()
        with patch.object(sys.modules["__main__"], "ChurnXGBPipeline", sentinel, create=True):
            model = load_model(paths.CHURN_MODEL)
            self.assertIs(sys.modules["__main__"].ChurnXGBPipeline, sentinel)
        customers = pd.read_csv(paths.CHURN_DATA, nrows=5).assign(balance=0, country="Spain")
        before = customers.copy()
        features = model.transform(customers)
        self.assertEqual(features.columns.tolist(), list(model.feature_columns))
        self.assertTrue(features.zero_balance.eq(1).all())
        results = score_customers(model, customers)
        self.assertTrue(results.expected_retained_value_idr.is_monotonic_decreasing)
        self.assertTrue(results.estimated_clv_idr.eq(campaign.CUSTOMER_VALUE).all())
        self.assertTrue(results.churn_score.between(0, 1).all())
        pd.testing.assert_frame_equal(before, customers)


class CampaignTests(TestCase):
    def test_tied_scores_are_included_without_mutating_results(self):
        scores = np.array([0.2, 0.5, 0.5, 0.9])
        results = pd.DataFrame({"churn_score": scores})
        threshold = campaign.quota_threshold(scores, 0.5)
        contacts = campaign.contact_list(results, threshold)
        self.assertEqual(contacts.prediction.tolist(), ["Stay", "Churn", "Churn", "Churn"])
        self.assertNotIn("prediction", results)
        self.assertEqual(campaign.campaign_estimate(scores, threshold)["contacts"], 3)

    def test_break_even_and_no_contacts(self):
        scores = np.array([0.2])
        self.assertEqual(
            campaign.campaign_estimate(scores, campaign.BREAK_EVEN_THRESHOLD)["net_benefit"], 0
        )
        empty = campaign.campaign_estimate(scores, 0.9)
        self.assertEqual((empty["contacts"], empty["roi"]), (0, 0))

    def test_gain_tracks_observed_outcomes_only(self):
        labels = campaign.observed_labels(pd.DataFrame({"Exited": [1, 0, 1]}))
        self.assertIsNone(campaign.observed_labels(pd.DataFrame({"target": [0, None, 1]})))
        gain = campaign.cumulative_gain(np.array([0.9, 0.6, 0.1]), labels, 2).set_index("contacts")
        self.assertEqual(gain.loc[2, "gain"], 0.5)
        self.assertEqual(gain.loc[3, "gain"], 1)
