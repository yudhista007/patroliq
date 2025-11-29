import streamlit as st
from utils.io_utils import load_parquet
import plotly.express as px

st.title("Home — Overview")

df = load_parquet()

# 🔥 IMPORTANT — Make dataset available globally
if "data" not in st.session_state:
    st.session_state["data"] = df

st.sidebar.header("Quick filters")
min_date, max_date = st.sidebar.date_input(
    "Date range",
    [
        df['Date'].min().date(),
        df['Date'].max().date()
    ]
)

# basic KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", f"{len(df):,}")
col2.metric("Unique Crime Types", f"{df['Primary Type'].nunique()}")
col3.metric("Districts", f"{df['District'].nunique() if 'District' in df.columns else 'N/A'}")
col4.metric("Overall Arrest Rate", f"{df['Arrest'].mean():.2%}" if 'Arrest' in df.columns else "N/A")

# Top crimes
st.subheader("Top 10 Crime Types")
top10 = df['Primary Type'].value_counts().head(10).reset_index()
top10.columns = ['Primary Type','Count']
fig = px.bar(top10, x='Primary Type', y='Count', title="Top 10 Crime Types")
st.plotly_chart(fig, use_container_width=True)
