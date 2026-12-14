"""Visual diagnostics for the selected contact policy."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import campaign
from lib.segments import SEGMENTS, segment_summary
from ui import theme


def show_gain(results, scores, contacts, use_sample) -> None:
    colors = theme.palette()
    primary, accent, _ = colors["series"]
    labels = campaign.observed_labels(results)
    if labels is None:
        st.info(
            "To see cumulative gain, include a complete binary outcome column such as `churn` or `exited`."
        )
        return
    if not labels.any():
        st.info("The outcome column contains no churn events. Cumulative gain is undefined.")
        return

    gain = campaign.cumulative_gain(scores, labels, contacts)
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


def show_policy_charts(scores, threshold) -> None:
    colors = theme.palette()
    primary, accent, _ = colors["series"]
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

    cutoffs, benefits_idr = campaign.benefit_curve(scores)
    benefits = benefits_idr / 1e6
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


def show_segments(results) -> None:
    primary = theme.palette()["series"][0]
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
