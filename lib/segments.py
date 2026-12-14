"""Customer groupings used for exploratory and scored data."""

import pandas as pd

from lib.customers import AGE_BINS

SEGMENTS = {
    "Product count": "products_number",
    "Country": "country",
    "Gender": "gender",
    "Activity status": "active_member",
    "Age group": "age",
}


def segment_summary(data, dimension, measure):
    """Use the notebook's finer age bands for exploratory analysis."""
    field = SEGMENTS[dimension]
    segment = data[field]
    if field == "age":
        if measure == "churn":
            bins = [17, 25, 30, 35, 40, 45, 50, 55, 60, 70, 120]
            labels = [
                "18–25",
                "26–30",
                "31–35",
                "36–40",
                "41–45",
                "46–50",
                "51–55",
                "56–60",
                "61–70",
                "71+",
            ]
        else:
            bins = AGE_BINS
            labels = ["18–35", "36–45", "46–60", "61+"]
        segment = pd.cut(segment, bins=bins, labels=labels)
    elif field == "active_member":
        segment = segment.map({0: "Inactive", 1: "Active"})
    else:
        segment = segment.astype(str)
    return data.groupby(segment, observed=True)[measure].agg(["mean", "size"])
