"""TransferLab dashboard. Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="TransferLab", page_icon="⚽", layout="wide")

from transferlab_app.core import apply_theme  # noqa: E402
from transferlab_app.views import how, live, price_tags, style  # noqa: E402

apply_theme()

pages = [
    st.Page(price_tags.render, title="Worth the price tag?", icon=":material/sell:", default=True),
    st.Page(live.render, title="Players now", icon=":material/person_search:", url_path="players"),
    st.Page(style.render, title="Style drift", icon=":material/timeline:", url_path="style"),
    st.Page(how.render, title="How it works", icon=":material/menu_book:", url_path="how"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("**TransferLab**")
    st.caption("What Premier League players are worth, what their stats say, and why the two differ. "
               "Ranges are empirical, not confidence intervals.")
nav.run()
