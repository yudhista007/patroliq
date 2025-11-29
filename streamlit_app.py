# streamlit_app.py
import streamlit as st

st.set_page_config(page_title="PatrolIQ — Smart Safety Analytics", layout="wide", initial_sidebar_state="expanded")

st.title("PatrolIQ — Smart Safety Analytics")
st.markdown("""
PatrolIQ is a crime analytics dashboard. Use the left sidebar to navigate pages:
- Home: Overview & quick filters
- Geomap: Geographic heatmaps & clusters
- Temporal: Time-based analysis & heatmaps
- DimRed: PCA / UMAP visualizations
- ModelMonitor: MLflow experiment & model info
""")
st.sidebar.header("Navigation")
st.sidebar.info("Use the 'Pages' menu in the left to open pages or click links below.")

st.markdown("Open the `pages` folder to view individual module pages for deeper analysis.")
