# pages/3_Temporal.py
import streamlit as st
from utils.io_utils import load_parquet
import plotly.express as px
import pandas as pd

st.title("Temporal Patterns")
df = load_parquet()
df['Hour'] = df['Date'].dt.hour
df['DayOfWeek'] = df['Date'].dt.day_name()

# Hourly chart
st.subheader("Hourly crime distribution")
hour_counts = df['Hour'].value_counts().sort_index().reset_index()
hour_counts.columns = ['Hour','Count']
fig = px.line(hour_counts, x='Hour', y='Count', title="Crimes by Hour")
st.plotly_chart(fig, use_container_width=True)

# Day vs Hour heatmap
st.subheader("Heatmap: Day of week vs Hour")
pivot = df.pivot_table(index='DayOfWeek', columns='Hour', values='ID', aggfunc='count').reindex(
    ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']).fillna(0)
fig = px.imshow(pivot.values, x=list(pivot.columns), y=list(pivot.index), labels=dict(x="Hour", y="Day"))
st.plotly_chart(fig, use_container_width=True)

# Monthly trend
st.subheader("Monthly trend")
month_counts = df['Date'].dt.month.value_counts().sort_index().reset_index()
month_counts.columns = ['Month','Count']
fig = px.bar(month_counts, x='Month', y='Count', title="Monthly crime counts")
st.plotly_chart(fig, use_container_width=True)
