"""Customer inputs, scoring and session-scoped results."""

import pandas as pd
import streamlit as st

from lib import churn, paths
from lib.customers import REQUIRED_COLUMNS, read_customers
from ui.resources import cached_model, load_sample
from ui.results import show_results


def clear_results() -> None:
    st.session_state.pop("churn_results", None)


def customer_input(use_sample):
    if use_sample:
        if paths.CHURN_DATA.is_file():
            return load_sample(paths.CHURN_DATA)
        st.info("The sample dataset is unavailable. Upload a CSV to continue.")
        return None

    upload = st.file_uploader("Customer CSV", type=["csv"], on_change=clear_results)
    if upload is None:
        return None
    try:
        return read_customers(upload)
    except ValueError as error:
        st.error(str(error))
        return None


def scoring_tab() -> None:
    st.subheader("Build a contact list")
    if not paths.CHURN_MODEL.is_file():
        st.warning(
            "The XGBoost pipeline is missing. Restore the joblib file in the model directory to enable scoring."
        )
        return
    left, right = st.columns([2, 1])
    with left.expander("CSV format and required columns"):
        st.markdown("Include `" + "`, `".join(REQUIRED_COLUMNS) + "`.")
        st.markdown(
            "Use one row per customer. Enter a product count from 1 to 4 and use "
            "`1` for active members or `0` for inactive members. "
            "Enter a whole age from 18 to 120 and a nonnegative balance. "
            "Use France, Germany or Spain for country and Female or Male for gender.\n\n"
            "Include `customer_id` to match predictions to your records. Add a binary "
            "`churn` column (1 = left, 0 = stayed) to see cumulative gain."
        )
    policy = right.radio(
        "Contact selection",
        ["Contact quota", "Score threshold"],
        help="Choose a share of the highest-risk customers or set a fixed minimum score.",
    )
    template = pd.DataFrame(
        [
            [15634602, "France", "Female", 42, 0.0, 1, 1],
            [15619304, "Germany", "Female", 52, 125510.82, 3, 0],
        ],
        columns=["customer_id", *REQUIRED_COLUMNS],
    )
    left.download_button(
        "Download CSV template",
        template.to_csv(index=False).encode(),
        "churn_template.csv",
        "text/csv",
    )
    source = st.radio(
        "Data source", ["Upload CSV", "Use sample data"], horizontal=True, on_change=clear_results
    )
    use_sample = source == "Use sample data"
    customers = customer_input(use_sample)
    if customers is None:
        return
    st.write(f"**{len(customers):,} customers** ready to score.")
    if st.button("Run predictions", type="primary", width="stretch"):
        with st.spinner("Calculating churn scores…"):
            model = cached_model(paths.CHURN_MODEL)
            st.session_state["churn_results"] = churn.score_customers(model, customers)
    if "churn_results" in st.session_state:
        show_results(st.session_state["churn_results"], policy, use_sample)
