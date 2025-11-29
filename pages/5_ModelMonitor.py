# pages/5_ModelMonitor.py

import streamlit as st
import mlflow
from mlflow import MlflowClient
import pandas as pd

st.title("Model Monitoring — MLflow")

# --- LOAD MLFLOW URI SAFELY ---
MLFLOW_URI = None
try:
    if "MLFLOW_URI" in st.secrets:
        MLFLOW_URI = st.secrets["MLFLOW_URI"]
except Exception:
    pass

if MLFLOW_URI:
    st.info(f"Using MLflow Tracking URI: {MLFLOW_URI}")
    client = MlflowClient(tracking_uri=MLFLOW_URI)
else:
    st.warning("Using local MLflow tracking (./mlruns)")
    client = MlflowClient()

# ---- LIST EXPERIMENTS ----
try:
    # This works on ALL old MLflow versions
    exps = client.search_experiments()
except Exception as e:
    st.error(f"Failed to list experiments: {e}")
    st.stop()

if not exps:
    st.error("No MLflow experiments found in MLflow tracking directory.")
    st.stop()

exp_names = [e.name for e in exps]
sel = st.selectbox("Select experiment", exp_names)

# ---- SHOW RUNS ----
if sel:
    exp = next(e for e in exps if e.name == sel)

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.silhouette DESC"],
        max_results=50
    )

    st.write(f"Found **{len(runs)}** runs in experiment **{sel}**")

    rows = []
    for r in runs:
        rows.append({
            "run_id": r.info.run_id,
            "params": r.data.params,
            "metrics": r.data.metrics
        })

    st.dataframe(rows, use_container_width=True)

    if runs:
        best = runs[0]
        st.subheader("Top Run (Highest Silhouette)")
        st.metric("Silhouette Score", best.data.metrics.get("silhouette", "N/A"))

        st.write("Run Parameters:")
        st.json(best.data.params)

        st.write("Run Metrics:")
        st.json(best.data.metrics)

        st.write("Artifact URI:")
        st.code(best.info.artifact_uri)
