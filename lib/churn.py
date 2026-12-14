"""Rank customers by balance-adjusted expected retained value."""

import numpy as np
import pandas as pd

from lib.campaign import CUSTOMER_VALUE, RETENTION_RATE
from lib.customers import REQUIRED_COLUMNS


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
