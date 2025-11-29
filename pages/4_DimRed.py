import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

st.title("Dimensionality Reduction")

# Ensure data exists
if "data" not in st.session_state:
    st.error("⚠️ Dataset not loaded. Please upload the dataset from the Data Upload page.")
    st.stop()

df = st.session_state["data"]

# Select numeric features only
numeric_df = df.select_dtypes(include=["float64", "int64"])

if numeric_df.empty:
    st.error("No numeric columns found for PCA. Please preprocess the dataset first.")
    st.stop()

st.write("Using the following numeric features:")
st.write(numeric_df.columns.tolist())

# ✅ Step 1: Handle NaN values 
imputer = SimpleImputer(strategy="median")
X_clean = imputer.fit_transform(numeric_df)

# ✅ Step 2: Standardize
sc = StandardScaler()
X_s = sc.fit_transform(X_clean)

# ✅ Step 3: PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_s)

# Show explained variance
st.subheader("Explained Variance Ratio")
st.write(pca.explained_variance_ratio_)

# Plot PCA Result
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(X_pca[:, 0], X_pca[:, 1])
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("PCA Scatter Plot")
st.pyplot(fig)
