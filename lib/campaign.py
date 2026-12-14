"""Contact selection, expected value and cumulative gain for scored customers."""

import numpy as np
import pandas as pd

CONTACT_COST = 300_000
CUSTOMER_VALUE = 5_000_000
RETENTION_RATE = 0.30
EXPECTED_VALUE = RETENTION_RATE * CUSTOMER_VALUE
BREAK_EVEN_THRESHOLD = CONTACT_COST / EXPECTED_VALUE


def quota_threshold(scores: np.ndarray, share: float) -> float:
    """Use a quantile cutoff so everyone tied at the threshold is included."""
    if not 0 < share <= 1 or not len(scores):
        raise ValueError("Provide scores and a contact share between zero (exclusive) and one.")
    return float(np.quantile(scores, 1 - share))


def contact_list(results: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Apply a policy without modifying the previously scored batch."""
    return results.assign(prediction=np.where(results["churn_score"] >= threshold, "Churn", "Stay"))


def campaign_estimate(scores: np.ndarray, threshold: float) -> dict[str, float | int]:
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


def benefit_curve(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare the same campaign assumptions across candidate cutoffs in IDR."""
    cutoffs = np.arange(5, 96) / 100
    benefits = [campaign_estimate(scores, cutoff)["net_benefit"] for cutoff in cutoffs]
    return cutoffs, np.asarray(benefits)


def observed_labels(customers: pd.DataFrame) -> np.ndarray | None:
    """Return complete binary outcomes for gain analysis when available."""
    columns = {name.strip().lower(): name for name in customers}
    for key in ["churn", "exited", "is_churn", "label", "target"]:
        if key in columns:
            labels = pd.to_numeric(customers[columns[key]], errors="coerce")
            if labels.isin([0, 1]).all():
                return labels.to_numpy()
    return None


def cumulative_gain(scores: np.ndarray, labels: np.ndarray, contacts: int) -> pd.DataFrame:
    """Include the exact contact count in the gain curve, even for small batches."""
    if len(labels) != len(scores) or not labels.any() or not 0 <= contacts <= len(scores):
        raise ValueError(
            "Gain requires matching outcomes, a churn event and a valid contact count."
        )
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
