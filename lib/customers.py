"""Validate the input schema before encoding customer features."""

from typing import BinaryIO

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["country", "gender", "age", "balance", "products_number", "active_member"]
AGE_BINS = [17, 35, 45, 60, 120]
CATEGORIES = {"country": ("France", "Germany", "Spain"), "gender": ("Female", "Male")}
DISCRETE = {"products_number": (1, 2, 3, 4), "active_member": (0, 1)}


def read_customers(source: BinaryIO) -> pd.DataFrame:
    """Preserve identifiers such as 00123 when reading uploaded CSV files."""
    try:
        data = pd.read_csv(source, dtype={"customer_id": "string"})
    except ValueError as error:
        raise ValueError("Upload a UTF-8 CSV with a header row.") from error
    return validate_customers(data)


def validate_customers(data: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy, retaining additional fields for export."""
    missing = [name for name in REQUIRED_COLUMNS if name not in data]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if data.empty:
        raise ValueError("Add at least one customer below the header row.")
    data = data.copy()
    for name, categories in CATEGORIES.items():
        values = data[name].astype("string").str.strip().str.title()
        if not values.isin(categories).all():
            raise ValueError(f"Use only {', '.join(categories)} in `{name}`.")
        data[name] = values.astype(str)
    for name in ("age", "balance", *DISCRETE):
        values = pd.to_numeric(data[name], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"Enter a valid number in every row of `{name}`.")
        data[name] = values
    if not data["age"].between(AGE_BINS[0] + 1, AGE_BINS[-1]).all() or (data["age"] % 1 != 0).any():
        raise ValueError("Use whole ages from 18 to 120 in `age`.")
    if (data["balance"] < 0).any():
        raise ValueError("Enter a nonnegative `balance` for each customer.")
    for name, valid in DISCRETE.items():
        if not data[name].isin(valid).all():
            raise ValueError(f"Use only {', '.join(map(str, valid))} in `{name}`.")
        data[name] = data[name].astype(int)
    return data
