"""Check a building: does the DPE's prediction match what Paris electrically heated buildings actually use?

Run from the repository root:  streamlit run app/streamlit_app.py
Entry point with two pages: check.py (look up a building or a building type) and about.py (the study in brief).
Shared helpers in app_common.py. The app reads only data/processed/app_buildings.parquet (written by
src/report/app_data.py), results/app_peer_groups.csv and results/results.json; it does no modelling.
"""
import streamlit as st

from app_common import inject_css

st.set_page_config(page_title="Check a building: DPE vs metered use (Paris)", page_icon="🏢", layout="wide")
inject_css()
st.navigation([st.Page("check.py", title="Check a building", icon=":material/search:", default=True),
               st.Page("about.py", title="About the study", icon=":material/info:")],
              position="top").run()
