"""TransferLab dashboard. Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="TransferLab", page_icon="⚽", layout="wide")

from transferlab_app.core import apply_theme  # noqa: E402
from transferlab_app.views import errors, forecast, method, performance  # noqa: E402

apply_theme()

pages = [
    st.Page(forecast.render, title="Player forecast", icon=":material/query_stats:", default=True),
    st.Page(performance.render, title="Model performance", icon=":material/bar_chart:", url_path="performance"),
    st.Page(errors.render, title="Error analysis", icon=":material/troubleshoot:", url_path="errors"),
    st.Page(method.render, title="Methodology", icon=":material/menu_book:", url_path="methodology"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("**TransferLab**")
    st.caption("Out-of-sample forecasts of Premier League players' next-season Transfermarkt value. "
               "Ranges are empirical forecast ranges, not confidence intervals.")
nav.run()
