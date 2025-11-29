import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from joblib import load
import os

@st.cache_data
def load_parquet(path=r"C:\Mystuff\patroliq\data\chicago_crimes_500k.parquet"):
    return pd.read_parquet(path)

@st.cache_data
def load_model(path=r"C:\Mystuff\patroliq\models\kmeans_k_10.joblib"):
    if os.path.exists(path):
        return load(path)
    return None

def prepare_map_sample(df, n=50000, random_state=42):
    if len(df) > n:
        return df.sample(n=n, random_state=random_state)
    return df
