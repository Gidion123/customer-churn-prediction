"""Streamlit dashboard for scoring churn risk and planning retention campaigns."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lib import churn, paths, theme

st.set_page_config(page_title="Customer Churn", layout="wide", initial_sidebar_state="collapsed")
theme.setup()
colors = theme.palette()
primary, accent, _ = colors["series"]
SEGMENTS = {
    "Product count": "products_number",
    "Country": "country",
    "Gender": "gender",
    "Activity status": "active_member",
    "Age group": "age",
}


def clear_results():
    st.session_state.pop("churn_results", None)


def read_customers(use_sample):
    if use_sample:
        if paths.CHURN_DATA.is_file():
            return churn.load_sample(paths.CHURN_DATA)
        st.info("The sample dataset is unavailable. Upload a CSV to continue.")
        return None

    upload = st.file_uploader("Customer CSV", type=["csv"], on_change=clear_results)
    if upload is None:
        return None
    try:
        data = pd.read_csv(upload)
    except (ValueError, UnicodeError):
        st.error("We couldn't read this file. Upload a UTF-8 CSV with a header row.")
        return None
    missing = [column for column in churn.REQUIRED_COLUMNS if column not in data]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return None
    if data.empty:
        st.warning("Add at least one customer below the header row.")
        return None
    for column in ["age", "balance", "products_number", "active_member"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column]).all():
            st.error(f"Enter a valid number in every row of `{column}`.")
            return None
    for column, valid in [("products_number", [1, 2, 3, 4]), ("active_member", [0, 1])]:
        if not data[column].isin(valid).all():
            st.error(f"Use only {', '.join(map(str, valid))} in `{column}`.")
            return None
        data[column] = data[column].astype(int)
    return data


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
            bins = churn.AGE_BINS
            labels = ["18–35", "36–45", "46–60", "61+"]
        segment = pd.cut(segment, bins=bins, labels=labels)
    elif field == "active_member":
        segment = segment.map({0: "Inactive", 1: "Active"})
    else:
        segment = segment.astype(str)
    return data.groupby(segment, observed=True)[measure].agg(["mean", "size"])


def show_gain(results, scores, contacts, use_sample):
    labels = churn.observed_labels(results)
    if labels is None:
        st.info(
            "To see cumulative gain, include a complete binary outcome column such as `churn` or `exited`."
        )
        return
    if not labels.any():
        st.info("The outcome column contains no churn events. Cumulative gain is undefined.")
        return

    gain = churn.cumulative_gain(scores, labels, contacts)
    current = gain.loc[gain["contacts"] == contacts].iloc[0]
    fig = go.Figure()
    fig.add_scatter(
        x=gain["share"],
        y=gain["gain"],
        mode="lines",
        name="Model ranking",
        line={"color": primary, "width": 2.5},
        customdata=gain[["contacts", "reached"]],
        hovertemplate="%{x:.1%} contacted · %{y:.1%} recall<br>%{customdata[0]:,} contacts · %{customdata[1]:,} churners reached<extra></extra>",
    )
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random outreach",
        line={"color": colors["muted"], "dash": "dash"},
        hovertemplate="%{x:.0%} contacted · %{y:.0%} expected recall<extra></extra>",
    )
    fig.add_scatter(
        x=[current["share"]],
        y=[current["gain"]],
        mode="markers",
        name="Current selection",
        marker={"size": 14, "color": accent, "symbol": "diamond"},
        hovertemplate="%{x:.1%} contacted · %{y:.1%} recall<extra></extra>",
    )
    fig.update_layout(
        title="Cumulative gain",
        xaxis_title="Share contacted, highest risk first",
        yaxis_title="Share of observed churners reached",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
    )
    theme.chart(fig, 400)
    if contacts:
        lift = current["gain"] / current["share"]
        st.write(
            f"The selected **{contacts:,} customers** include **{int(current['reached']):,} of "
            f"{int(labels.sum()):,}** observed churners. That gives **{current['gain']:.1%} recall** "
            f"and **{lift:.2f}× lift** over random outreach."
        )
    else:
        st.info("No scores meet the current cutoff. Lower the threshold to include customers.")
    if use_sample:
        st.warning(
            "This sample includes training rows, so the curve may overstate performance on new customers. "
            "On the held-out test set, the calibrated 0.20 policy reached 228 of 306 churners."
        )


def show_results(results, policy, use_sample):
    # Changing the contact policy only changes the selection. Reuse the cached scores.
    results = results.copy()
    scores = results["churn_score"].to_numpy()
    if policy == "Contact quota":
        share = st.slider("Target share of customers to contact", 5, 60, 30, 1, format="%d%%") / 100
        threshold = float(np.quantile(scores, 1 - share))
        st.caption(
            f"The top {share:.0%} corresponds to a score cutoff of {threshold:.3f}. Ties can change the final count."
        )
    else:
        threshold = st.slider("Minimum churn score", 0.05, 0.95, churn.BREAK_EVEN_THRESHOLD, 0.01)
        st.caption(
            "The notebook applied 0.20 to calibrated probabilities. Using the same cutoff on raw "
            "XGBoost scores can select a different share of customers."
        )

    results["prediction"] = np.where(scores >= threshold, "Churn", "Stay")
    estimate = churn.campaign_estimate(scores, threshold)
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

    fig = go.Figure(go.Histogram(x=scores, nbinsx=50, marker_color=primary, name="Customers"))
    fig.add_vline(
        x=threshold,
        line_width=2,
        line_dash="dash",
        line_color=colors["text"],
        annotation_text=f"Cutoff {threshold:.2f}",
        annotation_position="top",
    )
    fig.update_layout(
        title="Distribution of churn scores",
        xaxis_title="Churn score",
        yaxis_title="Customers",
        bargap=0.05,
        showlegend=False,
    )
    theme.chart(fig, 360)
    st.caption("The outreach list includes everyone at or above the dashed line.")

    cutoffs = np.arange(5, 96) / 100
    benefits = [churn.campaign_estimate(scores, cutoff)["net_benefit"] / 1e6 for cutoff in cutoffs]
    peak = int(np.argmax(benefits))
    fig = go.Figure(
        go.Scatter(
            x=cutoffs,
            y=benefits,
            mode="lines",
            line={"color": primary, "width": 2},
            name="Net benefit",
            hovertemplate="Cutoff %{x:.2f}<br>IDR %{y:,.1f} million<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[cutoffs[peak]],
        y=[benefits[peak]],
        mode="markers+text",
        marker={"size": 11, "color": accent},
        text=[f"Peak at {cutoffs[peak]:.2f}"],
        textposition="middle right",
        name="Highest estimate",
    )
    fig.add_vline(x=threshold, line_width=2, line_dash="dash", line_color=colors["muted"])
    fig.update_layout(
        title="Estimated net benefit by cutoff",
        xaxis_title="Score cutoff",
        yaxis_title="Net benefit (IDR millions)",
    )
    theme.chart(fig, 360)
    st.caption(
        "The peak depends on the campaign assumptions. Compare nearby cutoffs with your team's contact capacity."
    )

    st.divider()
    show_gain(results, scores, estimate["contacts"], use_sample)
    dimension = st.selectbox("Group churn scores by", list(SEGMENTS), index=1)
    summary = segment_summary(results, dimension, "churn_score").sort_values("mean")
    fig = go.Figure(
        go.Bar(
            x=summary["mean"],
            y=summary.index.astype(str),
            orientation="h",
            marker_color=primary,
            text=summary["mean"].map("{:.1%}".format),
            textposition="outside",
            customdata=summary["size"],
            hovertemplate="%{y}<br>Mean score %{x:.1%}<br>%{customdata:,} customers<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Mean churn score by {dimension.lower()}",
        xaxis_title="Mean churn score",
        xaxis_tickformat=".0%",
        showlegend=False,
    )
    theme.chart(fig, max(280, 60 + 42 * len(summary)))


def scoring_tab():
    st.subheader("Build a contact list")
    if not paths.CHURN_MODEL.is_file():
        st.warning(
            "The XGBoost pipeline is missing. Restore the joblib file in the model directory to enable scoring."
        )
        return
    model = churn.load_model(paths.CHURN_MODEL)
    left, right = st.columns([2, 1])
    with left.expander("CSV format and required columns"):
        st.markdown("Include `" + "`, `".join(churn.REQUIRED_COLUMNS) + "`.")
        st.markdown(
            "Use one row per customer. Enter a product count from 1 to 4 and use "
            "`1` for active members or `0` for inactive members.\n\n"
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
        columns=["customer_id", *churn.REQUIRED_COLUMNS],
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
    customers = read_customers(use_sample)
    if customers is None:
        return
    st.write(f"**{len(customers):,} customers** ready to score.")
    if st.button("Run predictions", type="primary", width="stretch"):
        with st.spinner("Calculating churn scores…"):
            st.session_state["churn_results"] = churn.score_customers(model, customers)
    if "churn_results" in st.session_state:
        show_results(st.session_state["churn_results"], policy, use_sample)


def data_tab():
    if not paths.CHURN_DATA.is_file():
        st.info("Add the original bank dataset to data/raw to explore customer segments.")
        return
    data = churn.load_sample(paths.CHURN_DATA)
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


def model_tab():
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
    st.download_button(
        "Download notebook",
        paths.NOTEBOOK.read_bytes(),
        file_name=paths.NOTEBOOK.name,
        mime="application/x-ipynb+json",
    )
