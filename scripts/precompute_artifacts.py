import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
from sklearn.cluster import KMeans

df = pd.read_parquet(r"C:\Mystuff\patroliq\data\chicago_crimes_500k.parquet")

# --- FEATURE ENGINEERING ---
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Hour'] = df['Date'].dt.hour
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['Month'] = df['Date'].dt.month
df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)

severity_map = {
    "HOMICIDE": 5, "ROBBERY": 4, "ASSAULT": 3, "BATTERY": 3,
    "THEFT": 2, "BURGLARY": 2, "NARCOTICS": 2,
}
df['Severity'] = df['Primary Type'].map(severity_map).fillna(1)

num_cols = ['Hour','DayOfWeek','Month','IsWeekend','Latitude','Longitude','Severity']
X = df[num_cols].fillna(0)

# Scale
sc = StandardScaler()
X_s = sc.fit_transform(X)

# KMeans (cluster on lat/lng)
km = KMeans(n_clusters=7, random_state=42, n_init='auto').fit(X_s[:, [4,5]])
joblib.dump(km, r"C:\Mystuff\patroliq\models\kmeans_k_10.joblib")

# UMAP (100k sample)
sample = df.sample(100000, random_state=42)
X_emb = sample[num_cols].fillna(0)
X_emb_s = sc.transform(X_emb)

reducer = umap.UMAP(n_components=2, random_state=42)
embedding = reducer.fit_transform(X_emb_s)

joblib.dump(
    {'embedding': embedding, 'index': sample.index},
    r"C:/Mystuff/patroliq/models/umap_embedding.joblib"
)

print("Artifacts saved.")
