"""Streamlit layout and Plotly styles."""

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

LIGHT = {
    "series": ["#176677", "#aa591b", "#626a9e"],
    "text": "#52514e",
    "title": "#0b0b0b",
    "muted": "#626b67",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
}
DARK = {
    "series": ["#3987e5", "#d95926", "#199e70"],
    "text": "#c3c2b7",
    "title": "#ffffff",
    "muted": "#acada8",
    "grid": "#2c2c2a",
    "axis": "#383835",
}


def palette() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def set_chart_defaults() -> None:
    colors = palette()
    axis = {
        "showgrid": True,
        "gridcolor": colors["grid"],
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": colors["axis"],
        "ticks": "outside",
        "tickcolor": colors["axis"],
        "ticklen": 4,
        "tickfont": {"color": colors["muted"], "size": 12},
        "title_font": {"color": colors["text"], "size": 13},
        "automargin": True,
    }
    pio.templates["dashboard"] = go.layout.Template(
        layout=go.Layout(
            colorway=colors["series"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={
                "family": 'system-ui, -apple-system, "Segoe UI", sans-serif',
                "color": colors["text"],
                "size": 13,
            },
            title={
                "font": {"color": colors["title"], "size": 17},
                "x": 0,
                "xanchor": "left",
                "pad": {"b": 12},
            },
            xaxis=axis,
            yaxis=axis,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": colors["text"]},
            },
            margin={"l": 8, "r": 8, "t": 64, "b": 8},
            hoverlabel={"font": {"family": "system-ui, -apple-system, sans-serif", "size": 13}},
        )
    )
    pio.templates.default = "dashboard"


def chart(fig: go.Figure, height: int | None = None, **kw) -> None:

    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", **kw)


def render_header() -> None:

    # Held-out recall for each contact quota, from notebook section 12.
    rows = []
    for quota, recall in [(10, 40.5), (20, 61.4), (30, 74.5)]:
        value = f"{recall:.1f}%"
        rows.append(
            f'<div class="bar-row"><span>{quota}%</span><span class="track" aria-hidden="true">'
            f'<span class="fill" style="width:{recall}%"></span></span><strong>{value}</strong></div>'
        )
    st.html(f"""
        <section class="project-cover">
          <div><p class="credit">Banking analytics · Gidion Depari</p>
            <h1>Customer retention</h1>
            <p class="summary">Rank customers by churn risk and plan outreach around your team’s capacity.</p>
          </div>
          <div class="recall"><h2>Churn recall on the test set</h2>
            <p>Share contacted → share of churners reached</p>
            {"".join(rows)}
          </div>
        </section>
    """)


def setup() -> None:
    set_chart_defaults()
    st.html(Path(__file__).with_name("styles.css"))
    render_header()
