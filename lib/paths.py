from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHURN_MODEL = ROOT / "model" / "customer_churn_xgboost_pipeline_v1.joblib"
CHURN_DATA = ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
NOTEBOOK = ROOT / "notebook/churn_experiment.ipynb.ipynb"
