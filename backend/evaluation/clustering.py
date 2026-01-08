from typing import Any, Dict
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score


def clustering_scores(embeddings: Any) -> Dict[str, float]:
    """Compute simple clustering metrics for embeddings (expects array-like of shape [n_samples, dim])."""
    arr = np.array(embeddings)
    n_samples = arr.shape[0]
    if n_samples < 2:
        return {"silhouette": 0.0, "davies_bouldin": 0.0}
    # naive kmeans with k=2 for quick metrics
    from sklearn.cluster import KMeans

    k = 2 if n_samples >= 2 else 1
    kmeans = KMeans(n_clusters=k, random_state=42).fit(arr)
    labels = kmeans.labels_
    try:
        sil = float(silhouette_score(arr, labels))
    except Exception:
        sil = 0.0
    try:
        db = float(davies_bouldin_score(arr, labels))
    except Exception:
        db = 0.0
    return {"silhouette": sil, "davies_bouldin": db}
