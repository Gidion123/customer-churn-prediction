"""Choose a contact policy and display campaign estimates and exports."""

import streamlit as st

from lib import campaign
from ui.charts import show_gain, show_policy_charts, show_segments


def select_threshold(scores, policy):
    if policy == "Contact quota":
        share = st.slider("Target share of customers to contact", 5, 60, 30, 1, format="%d%%") / 100
        threshold = campaign.quota_threshold(scores, share)
        st.caption(
            f"The top {share:.0%} corresponds to a score cutoff of {threshold:.3f}. Ties can change the final count."
        )
    else:
        threshold = st.slider(
            "Minimum churn score", 0.05, 0.95, campaign.BREAK_EVEN_THRESHOLD, 0.01
        )
        st.caption(
            "The notebook applied 0.20 to calibrated probabilities. Using the same cutoff on raw "
            "XGBoost scores can select a different share of customers."
        )
    return threshold


def show_estimate(estimate) -> None:
    st.divider()
    metrics = st.columns(4)
    metrics[0].metric(
        "Customers to contact", f"{estimate['contacts']:,}", f"{estimate['share']:.1%} of customers"
    )
    metrics[1].metric("Estimated churners reached", f"{estimate['expected_churners']:,.0f}")
    metrics[2].metric("Estimated net benefit", f"IDR {estimate['net_benefit']:,.0f}")
    metrics[3].metric("Estimated ROI", f"{estimate['roi']:.0%}")
    st.caption(
        "These projections treat raw scores as approximate probabilities. They assume IDR 300,000 per contact, "
        "a 30% retention rate among customers who would leave, and IDR 5 million in lifetime value per customer."
    )


def show_priority_list(results) -> None:
    st.download_button(
        "Download priority list (CSV)",
        results.to_csv(index=False).encode(),
        "churn_priorities.csv",
        "text/csv",
        type="primary",
    )
    # Keep the CSV field names stable while putting the decision columns first in the preview.
    labels = {
        "customer_id": "Customer ID",
        "prediction": "Prediction",
        "churn_score": "Churn score",
        "expected_retained_value_idr": "Expected retained value (IDR)",
        "estimated_clv_idr": "Estimated lifetime value (IDR)",
        "risk_factors": "Risk factors",
        "churn": "Observed churn",
        "country": "Country",
        "gender": "Gender",
        "age": "Age",
        "balance": "Balance",
        "products_number": "Product count",
        "active_member": "Active member",
        "credit_score": "Credit score",
        "tenure": "Tenure",
        "credit_card": "Credit card",
        "estimated_salary": "Estimated salary",
    }
    st.dataframe(
        results.head(500),
        column_config=labels,
        column_order=[name for name in labels if name in results]
        + [name for name in results if name not in labels],
        width="stretch",
        hide_index=True,
        height=340,
    )
    st.caption(
        "The preview shows up to 500 customers ranked by expected retained value. "
        "Filter the full CSV to predictions marked Churn to see who meets the current cutoff. "
        "Risk factors summarize patterns from the study using simple rules."
    )


def show_results(results, policy, use_sample) -> None:
    scores = results["churn_score"].to_numpy()
    threshold = select_threshold(scores, policy)
    estimate = campaign.campaign_estimate(scores, threshold)
    show_estimate(estimate)
    show_priority_list(campaign.contact_list(results, threshold))
    show_policy_charts(scores, threshold)
    st.divider()
    show_gain(results, scores, estimate["contacts"], use_sample)
    show_segments(results)
