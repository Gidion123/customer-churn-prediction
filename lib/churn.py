"""Feature encoding, batch scoring and retention policy analysis."""

import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = ["country", "gender", "age", "balance", "products_number", "active_member"]
AGE_BINS = [17, 35, 45, 60, 120]

# These strings form part of the one-hot column names stored in the original booster.
MODEL_AGE_LABELS = ["<=35 thn", "36-45 thn", "46-60 thn", ">60 thn"]
MODEL_ACTIVITY = {0: "tidak aktif", 1: "aktif"}
FEATURES = ["country", "gender", "age", "balance", "products_cat", "zero_balance", "usia_x_aktif"]
CATEGORICAL_FEATURES = ["country", "gender", "products_cat", "usia_x_aktif"]

CONTACT_COST = 300_000
CUSTOMER_VALUE = 5_000_000
RETENTION_RATE = 0.30
EXPECTED_VALUE = RETENTION_RATE * CUSTOMER_VALUE
BREAK_EVEN_THRESHOLD = CONTACT_COST / EXPECTED_VALUE


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the seven features used by the notebook's final pipeline."""
    features = raw.copy()
    features["zero_balance"] = (raw["balance"] == 0).astype("int8")
    features["products_cat"] = raw["products_number"].astype(str).astype("category")
    age_band = pd.cut(raw["age"], bins=AGE_BINS, labels=MODEL_AGE_LABELS)
    activity = raw["active_member"].map(MODEL_ACTIVITY)
    features["usia_x_aktif"] = (age_band.astype(str) + " | " + activity).astype("category")
    return features


def encode_final_features(features, columns=None):
    """Match the training column names and order, including absent categories."""
    encoded = pd.get_dummies(features[FEATURES], columns=CATEGORICAL_FEATURES, dtype=float)
    encoded.columns = [
        str(name)
        .replace("<=", "s.d. ")
        .replace(">", "di atas ")
        .replace("[", "(")
        .replace("]", ")")
        for name in encoded.columns
    ]
    if columns is not None:
        encoded = encoded.reindex(columns=columns, fill_value=0)
    return encoded


class ChurnXGBPipeline:
    """Inference interface for the pipeline saved by the research notebook."""

    def __init__(self, model, feature_columns):
        self.model = model
        self.feature_columns = list(feature_columns)
        self.feature_version = "E_interaksi_aktif_v1"
        self.feature_contract = FEATURES.copy()
        self.categorical_features = CATEGORICAL_FEATURES.copy()

    def transform(self, raw):
        return encode_final_features(build_features(raw), self.feature_columns)

    def predict_proba(self, raw):
        return self.model.predict_proba(self.transform(raw))[:, 1]

    def predict(self, raw, threshold=0.5):
        return (self.predict_proba(raw) >= threshold).astype(int)


@st.cache_resource(show_spinner="Loading the churn model…")
def load_model(path):
    # Joblib resolves the class through the notebook's original module path.
    sys.modules["__main__"].ChurnXGBPipeline = ChurnXGBPipeline
    return joblib.load(path)


@st.cache_data(show_spinner="Loading sample customers…")
def load_sample(path):
    return pd.read_csv(path)


def risk_factors(customers: pd.DataFrame) -> list[str]:
    """Summarize up to two observed risk patterns per customer using fixed rules."""
    summaries = []
    for row in customers.itertuples():
        factors = []
        if row.products_number >= 3:
            factors.append(f"{int(row.products_number)} products")
        elif row.products_number == 1:
            factors.append("Single product")
        if 46 <= row.age <= 60 and row.active_member == 0:
            factors.append("Age 46–60 and inactive")
        elif 41 <= row.age <= 60:
            factors.append("Age 41–60")
        if str(row.country).strip().title() == "Germany":
            factors.append("Based in Germany")
        summaries.append(" + ".join(factors[:2]) or "No matching risk pattern")
    return summaries


def score_customers(model, customers: pd.DataFrame) -> pd.DataFrame:
    """Keep extra input columns for export and rank rows by estimated retained value."""
    scores = model.predict_proba(customers[REQUIRED_COLUMNS].copy())
    results = customers.copy()
    results["churn_score"] = np.round(scores, 4)

    # Section 12.7 scales customer lifetime value by balance relative to this batch.
    balances = customers["balance"].to_numpy(dtype=float)
    weights = 0.5 + 0.5 * balances / (balances.mean() or 1.0)
    lifetime_value = CUSTOMER_VALUE * (weights / weights.mean())
    results["estimated_clv_idr"] = lifetime_value.astype(int)
    results["expected_retained_value_idr"] = (scores * RETENTION_RATE * lifetime_value).astype(int)
    results["risk_factors"] = risk_factors(customers)
    return results.sort_values("expected_retained_value_idr", ascending=False)


def campaign_estimate(scores, threshold):
    """Estimate the campaign outcome under the notebook's fixed cost assumptions."""
    selected = scores[scores >= threshold]
    expected_churners = float(selected.sum())
    cost = len(selected) * CONTACT_COST
    benefit = expected_churners * EXPECTED_VALUE - cost
    return {
        "contacts": len(selected),
        "share": len(selected) / max(len(scores), 1),
        "expected_churners": expected_churners,
        "net_benefit": benefit,
        "roi": benefit / cost if cost else 0.0,
    }


def observed_labels(customers):
    """Return complete binary outcomes for gain analysis when available."""
    columns = {name.strip().lower(): name for name in customers}
    for key in ["churn", "exited", "is_churn", "label", "target"]:
        if key in columns:
            labels = pd.to_numeric(customers[columns[key]], errors="coerce")
            if labels.isin([0, 1]).all():
                return labels.to_numpy()
    return None


def cumulative_gain(scores, labels, contacts):
    """Include the exact contact count in the gain curve, even for small batches."""
    order = np.argsort(-scores, kind="stable")
    reached = np.r_[0, labels[order].cumsum()]
    counts = np.unique(np.append(np.linspace(0, len(scores), 51).round().astype(int), contacts))
    return pd.DataFrame(
        {
            "contacts": counts,
            "reached": reached[counts],
            "share": counts / len(scores),
            "gain": reached[counts] / reached[-1],
        }
    )
