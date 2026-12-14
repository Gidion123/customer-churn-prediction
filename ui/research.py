"""Render observed churn patterns and the held-out experiment."""

import plotly.graph_objects as go
import streamlit as st

from lib import paths
from lib.segments import SEGMENTS, segment_summary
from ui import theme
from ui.resources import load_sample


def data_tab() -> None:
    colors = theme.palette()
    primary = colors["series"][0]
    if not paths.CHURN_DATA.is_file():
        st.info("Add the original bank dataset to data/raw to explore customer segments.")
        return
    data = load_sample(paths.CHURN_DATA)
    baseline = data["churn"].mean()
    st.caption(
        f"The dataset covers {len(data):,} European retail banking customers. The observed churn rate is {baseline:.2%}."
    )
    dimension = st.selectbox("Group observed churn by", list(SEGMENTS))
    summary = segment_summary(data, dimension, "churn")
    fig = go.Figure(
        go.Bar(
            x=summary.index.astype(str),
            y=summary["mean"],
            marker_color=primary,
            text=summary["mean"].map("{:.1%}".format),
            textposition="outside",
            customdata=summary["size"],
            hovertemplate="%{x}<br>Churn rate %{y:.1%}<br>%{customdata:,} customers<extra></extra>",
        )
    )
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color=colors["text"],
        line_width=2,
        annotation_text=f"Overall {baseline:.1%}",
        annotation_position="top left",
    )
    fig.update_layout(
        title=f"Observed churn by {dimension.lower()}",
        yaxis_title="Churn rate",
        yaxis_tickformat=".0%",
        showlegend=False,
    )
    theme.chart(fig, 420)
    rates = summary["mean"]
    if dimension == "Product count":
        st.caption(
            f"Churn rose from {rates['2']:.2%} among customers with two products to "
            f"{rates['3']:.2%} among those with three. Only {summary.loc['4', 'size']:,} "
            "customers held four products, so interpret that group's result with care."
        )
    elif dimension == "Age group":
        st.caption(f"Churn peaked at {rates.max():.2%} for customers aged {rates.idxmax()}.")
    elif dimension == "Country":
        st.caption(
            f"Churn reached {rates['Germany']:.2%} in Germany, {rates['France']:.2%} "
            f"in France and {rates['Spain']:.2%} in Spain."
        )
    elif dimension == "Gender":
        st.caption(
            f"In this sample, {rates['Female']:.2%} of women and {rates['Male']:.2%} of men left the bank."
        )
    else:
        st.caption(
            f"Churn reached {rates['Inactive']:.2%} among inactive customers and "
            f"{rates['Active']:.2%} among active customers. The model also captures how this pattern varies with age."
        )

    st.divider()
    show_balance_distribution(data)


def show_balance_distribution(data) -> None:
    primary, accent, _ = theme.palette()["series"]
    fig = go.Figure()
    for label, outcome, color in [("Stayed", 0, primary), ("Left", 1, accent)]:
        fig.add_violin(
            y=data.loc[data["churn"] == outcome, "balance"],
            name=label,
            line_color=color,
            fillcolor=color,
            opacity=0.55,
            box_visible=True,
            meanline_visible=True,
            points=False,
        )
    fig.update_layout(
        title="Account balance by customer outcome", yaxis_title="Account balance (EUR)"
    )
    theme.chart(fig, 400)
    st.caption(
        "Many customers who stayed had a zero balance. The model represents a zero balance with its own indicator."
    )


def model_tab() -> None:
    primary = theme.palette()["series"][0]
    st.markdown("""
### Model inputs

The pipeline builds seven features from six CSV columns.

| Feature | How the model uses it |
| --- | --- |
| Country, gender, age and balance | Original customer attributes |
| Product count | A category for each number of products |
| Zero balance | An indicator for accounts with no balance |
| Age and activity | A combination of age band and membership status |
""")
    fig = go.Figure(
        go.Bar(
            x=[0.319, 0.214, 0.185],
            y=["Product count", "Age × activity", "Age"],
            orientation="h",
            marker_color=primary,
            texttemplate="%{x:.1%}",
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.1%} of total importance<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top three features by SHAP importance",
        xaxis_title="Share of total importance",
        xaxis_tickformat=".0%",
        xaxis_range=[0, 0.4],
        showlegend=False,
    )
    theme.chart(fig, 300)
    st.caption(
        "These three features accounted for 71.8% of total SHAP importance in the notebook. Permutation importance and XGBoost gain also ranked product count first."
    )
    st.markdown("""
### How the study set the contact threshold

A contact costs IDR 300,000. If a customer would otherwise leave, the expected value of a call is 30% of IDR 5 million, or IDR 1.5 million. Dividing the cost by that expected value gives a **break-even probability of 0.20**.

On 1,500 held-out customers, the calibrated policy selected **451 customers** and reached **228 of 306 churners**. The estimated net benefit was IDR 206.7 million at 152.8% ROI. Contacting everyone yielded an estimated IDR 9 million under the same assumptions.

### Interpreting the results

- **Evaluation metric.** Predicting that every customer would stay gives 79.6% accuracy. Precision and recall show how many churners the bank would reach and how many unnecessary calls it would make.
- **Model selection.** CatBoost and XGBoost performed similarly in cross-validation. The exported pipeline uses XGBoost.
- **Deployment.** The notebook produced calibrated probabilities and individual SHAP explanations. This app uses raw XGBoost scores and rule-based risk factors. Contact quotas let you plan outreach by rank.
""")
    st.subheader("Retention experiments")
    for title, detail in [
        (
            "Pilot outreach to the highest-risk 30%",
            "Reserve 20% of the priority list as a randomized control group to measure the effect of outreach.",
        ),
        (
            "Validate the cost assumptions",
            "The study estimated a positive return in 24 of 25 scenarios. Check contact costs, retention rates and customer lifetime value before setting a cutoff.",
        ),
        (
            "Investigate customers with three or four products",
            "Review product suitability, product-specific issues and the order in which customers close their accounts.",
        ),
        (
            "Test reactivation for inactive customers aged 46–60",
            "The age and activity interaction was a major contributor to risk. Test whether personal outreach improves retention for this group.",
        ),
        (
            "Collect behavioral signals",
            "Evaluate transaction frequency, complaint resolution time, digital engagement and declined offers in the next model iteration.",
        ),
    ]:
        with st.expander(title):
            st.write(detail)
