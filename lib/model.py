"""Reconstruct the feature contract of the notebook's serialized XGBoost pipeline."""

import sys
from threading import Lock

import joblib
import pandas as pd

from lib.customers import AGE_BINS

# These strings form part of the one-hot column names stored in the original booster.
MODEL_AGE_LABELS = ["<=35 thn", "36-45 thn", "46-60 thn", ">60 thn"]
MODEL_ACTIVITY = {0: "tidak aktif", 1: "aktif"}
FEATURES = ["country", "gender", "age", "balance", "products_cat", "zero_balance", "usia_x_aktif"]
CATEGORICAL_FEATURES = ["country", "gender", "products_cat", "usia_x_aktif"]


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


_load_lock = Lock()


def load_model(path) -> ChurnXGBPipeline:
    """Expose the notebook class only while restoring the trusted local model."""
    with _load_lock:
        namespace = vars(sys.modules["__main__"])
        name = ChurnXGBPipeline.__name__
        missing = object()
        previous = namespace.get(name, missing)
        namespace[name] = ChurnXGBPipeline
        try:
            return joblib.load(path)
        finally:
            if previous is missing:
                namespace.pop(name, None)
            else:
                namespace[name] = previous
