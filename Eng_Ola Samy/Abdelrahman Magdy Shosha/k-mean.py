"""K-Means clustering example using the Iris dataset (labels are used only for evaluation)."""
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

def main():
    data = load_iris()
    X = StandardScaler().fit_transform(data.data)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_ids = model.fit_predict(X)

    print("Algorithm: K-Means")
    print(f"Inertia: {model.inertia_:.3f}")
    print(f"Silhouette score: {silhouette_score(X, cluster_ids):.3f}")
    # Ground-truth labels are not used to train K-Means; this is an optional evaluation.
    print(f"Adjusted Rand Index (evaluation only): "
          f"{adjusted_rand_score(data.target, cluster_ids):.3f}")

if __name__ == "__main__":
    main()
