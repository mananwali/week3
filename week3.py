import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

# ==========================================================
# Load the Iris Dataset
# ==========================================================
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y_true = iris.target
target_names = iris.target_names

# Standardize features before K-Means and PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# Assignment 1 & Mini Project 3: Apply K-Means (k=3)
# ==========================================================
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_cluster = kmeans.fit_predict(X_scaled)

# Add results to a DataFrame for inspection
results_df = X.copy()
results_df["True Label"] = [target_names[i] for i in y_true]
results_df["Predicted Cluster"] = y_cluster

print("--- First 10 Rows with True Labels & Predicted Clusters ---")
print(results_df.head(10))

# ==========================================================
# Assignment 2: Apply PCA to Reduce Dataset Dimensions
# ==========================================================
# Reduce from 4 features down to 2 principal components for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)

print("\n--- PCA Explained Variance Ratio ---")
print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")
print(f"Total variance retained: {pca.explained_variance_ratio_.sum():.4f}")

# ==========================================================
# Mini Project 3: Compare Predicted Clusters vs True Labels
# ==========================================================
print("\n--- Crosstab: Predicted Clusters vs True Labels ---")
comparison_table = pd.crosstab(
    pd.Series(y_cluster, name="Predicted Cluster"),
    pd.Series([target_names[i] for i in y_true], name="True Label")
)
print(comparison_table)

ari = adjusted_rand_score(y_true, y_cluster)
print(f"\nAdjusted Rand Index (cluster-to-label alignment): {ari:.4f}")

# ==========================================================
# Visualize Clusters vs True Labels (Scatter Plot)
# ==========================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left plot: K-Means Predicted Clusters
scatter1 = axes[0].scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=y_cluster, cmap="viridis", s=50, edgecolor="k", alpha=0.8
)
axes[0].scatter(
    centers_pca[:, 0], centers_pca[:, 1],
    c="red", marker="X", s=200, edgecolor="black", label="Centroids"
)
axes[0].set_title("K-Means Clusters (k=3) in PCA 2D Space")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].legend()

# Right plot: True Iris Species Labels
scatter2 = axes[1].scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=y_true, cmap="viridis", s=50, edgecolor="k", alpha=0.8
)
axes[1].set_title("True Iris Labels in PCA 2D Space")
axes[1].set_xlabel("Principal Component 1")
axes[1].set_ylabel("Principal Component 2")
handles, _ = scatter2.legend_elements()
axes[1].legend(handles, target_names, title="Species")

plt.tight_layout()
plt.savefig("iris_clusters_comparison.png")  # Saves the side-by-side plot
plt.show()

print("\nDone! Saved comparison plot to 'iris_clusters_comparison.png'.")