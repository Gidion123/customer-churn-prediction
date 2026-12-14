"""Share only bundled project resources across sessions."""

import pandas as pd
import streamlit as st

from lib.customers import validate_customers
from lib.model import load_model

cached_model = st.cache_resource(show_spinner="Loading the churn model…")(load_model)


@st.cache_data(show_spinner="Loading sample customers…")
def load_sample(path):
    return validate_customers(pd.read_csv(path))
