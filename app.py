"""Streamlit dashboard for scoring churn risk and planning retention campaigns."""

import streamlit as st

from lib import paths
from ui import theme
from ui.research import data_tab, model_tab
from ui.scoring import scoring_tab


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn", layout="wide", initial_sidebar_state="collapsed"
    )
    theme.setup()
    metrics = st.container(key="summary").columns(5)
    metrics[0].metric("Test ROC-AUC", "0.868")
    metrics[1].metric("Test PR-AUC", "0.697")
    metrics[2].metric("Recall at 0.20", "74.5%")
    metrics[3].metric("Precision at 0.20", "50.6%")
    metrics[4].metric("Estimated campaign ROI", "152.8%")
    st.caption(
        "The notebook evaluated isotonic calibration on 1,500 held-out customers. "
        "The app uses raw XGBoost scores. Estimated ROI depends on the campaign cost assumptions."
    )

    scoring, data, model = st.tabs(["Score customers", "Explore the data", "How the model works"])
    with scoring:
        scoring_tab()
    with data:
        data_tab()
    with model:
        model_tab()

    with st.sidebar:
        st.subheader("Research notebook")
        if paths.NOTEBOOK.is_file():
            st.download_button(
                "Download notebook",
                paths.NOTEBOOK.read_bytes(),
                file_name=paths.NOTEBOOK.name,
                mime="application/x-ipynb+json",
            )


if __name__ == "__main__":
    main()
