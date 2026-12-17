"""TransferLab dashboard. Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="TransferLab", page_icon="⚽", layout="wide")

from transferlab_app.core import apply_theme  # noqa: E402
from transferlab_app.views import errors, forecast, live, method, performance, price_tags  # noqa: E402

apply_theme()

pages = [
    st.Page(price_tags.render, title="Worth the price tag?", icon=":material/sell:", default=True),
    st.Page(live.render, title="Players now", icon=":material/person_search:", url_path="players"),
    st.Page(forecast.render, title="Past forecasts", icon=":material/query_stats:", url_path="past"),
    st.Page(performance.render, title="Model performance", icon=":material/bar_chart:", url_path="performance"),
    st.Page(errors.render, title="Error analysis", icon=":material/troubleshoot:", url_path="errors"),
    st.Page(method.render, title="Methodology", icon=":material/menu_book:", url_path="methodology"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("**TransferLab**")
    st.caption("Prices and forecasts of Premier League players' next-season Transfermarkt value. "
               "Ranges are empirical forecast ranges, not confidence intervals.")
nav.run()
