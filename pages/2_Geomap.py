# pages/2_Geomap.py
import streamlit as st
from utils.io_utils import load_parquet, prepare_map_sample, load_model
import plotly.express as px
import pandas as pd

st.title("Geographic Map & Clusters")
df = load_parquet()
sample = prepare_map_sample(df, n=50000)

# Select mode
mode = st.sidebar.selectbox("Map mode", ["Heatmap (density)", "Cluster map (KMeans)"])
if mode == "Heatmap (density)":
    st.subheader("Crime density heatmap (sample)")
    fig = px.density_mapbox(sample, lat='Latitude', lon='Longitude', radius=8,
                            center=dict(lat=41.85, lon=-87.65), zoom=9, mapbox_style="open-street-map")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.subheader("Cluster map using KMeans model (if available)")
    km = load_model()
    if km is None:
        st.warning("No KMeans model found in models/kmeans_best.joblib. Run clustering notebook and save the model there.")
    else:
        # assign clusters on sample (use scaled lat/lon if model expects normalized coords)
        sample['cluster'] = km.predict(sample[['Latitude','Longitude']]) if hasattr(km,'predict') else km.predict(sample[['Lat_norm','Lon_norm']])
        fig = px.scatter_mapbox(sample, lat='Latitude', lon='Longitude', color='cluster', zoom=9, mapbox_style="open-street-map",
                                title="KMeans cluster map (sample)")
        st.plotly_chart(fig, use_container_width=True)

st.markdown("**Tip:** Hover markers to inspect individual incidents.")
