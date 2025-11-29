import os
import joblib
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Load processed feature dataset
X = joblib.load("models/processed_features.joblib")

model_dir = "models/"
results = []

for file in os.listdir(model_dir):
    if file.startswith("kmeans_k_") and file.endswith(".joblib"):
        model_path = os.path.join(model_dir, file)
        print(f"Evaluating {file}")

        model = joblib.load(model_path)
        labels = model.labels_

        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        
        results.append({
            "model": file,
            "k": model.n_clusters,
            "silhouette": sil,
            "davies_bouldin": db,
            "calinski_harabasz": ch
        })

# Sort by best silhouette + lowest DBI
results_sorted = sorted(results, key=lambda x: (-x["silhouette"], x["davies_bouldin"]))

print("\n===== MODEL RANKING =====")
for r in results_sorted:
    print(f"K={r['k']}: Silhouette={r['silhouette']:.4f}, DBI={r['davies_bouldin']:.4f}, CH={r['calinski_harabasz']:.1f}")
