"""Check a building: does the DPE's prediction match what Paris electrically heated buildings actually use?

Run from the repository root:  streamlit run app/streamlit_app.py
Entry point with three pages: check.py (look up a building or a building type), about.py (the study in brief) and
france.py (the same model in other French departments, a check on Paris). Shared helpers in app_common.py. The app
reads only data/processed/app_buildings.parquet (written by src/v3/app_data.py), results/app_peer_groups.csv,
results/results.json and the small France files in results/ (france_*.csv, france_departments.geojson); it does no
modelling.
"""
import streamlit as st

from app_common import inject_css

st.set_page_config(page_title="Check a building: DPE vs metered use (Paris)", page_icon="🏢", layout="wide")
inject_css()
st.navigation([st.Page("check.py", title="Check a building", icon=":material/search:", default=True),
               st.Page("about.py", title="About the study", icon=":material/info:"),
               st.Page("france.py", title="Beyond Paris", icon=":material/public:")],
              position="top").run()
