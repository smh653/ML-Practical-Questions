# Q5_Clustering.py

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt

# 1. Prepare Data
iris = load_iris()
X = iris.data

# We'll visualize the results using the first two features (Sepal length and width)
X_vis = X[:, :2]

# The Iris dataset has 3 natural clusters (species)
n_clusters = 3

print(f"--- Running Clustering Algorithms with k={n_clusters} ---")

# --- K-Means Clustering ---
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)
print("\nK-Means Clustering complete.")
# print("K-Means Labels:", kmeans_labels)

# --- Gaussian Mixture Model (GMM) ---
gmm = GaussianMixture(n_components=n_clusters, random_state=42)
gmm_labels = gmm.fit_predict(X)
print("Gaussian Mixture Model Clustering complete.")
# print("GMM Labels:", gmm_labels)

# --- Hierarchical Clustering (Agglomerative) ---
hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
hierarchical_labels = hierarchical.fit_predict(X)
print("Hierarchical Clustering complete.")
# print("Hierarchical Labels:", hierarchical_labels)

# --- Visualization (using the first two features) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Clustering Results (First 2 Features)', fontsize=16)

# K-Means Plot
axes[0].scatter(X_vis[:, 0], X_vis[:, 1], c=kmeans_labels, cmap='viridis', edgecolor='k', s=50)
axes[0].set_title('K-Means Clustering')
axes[0].set_xlabel('Sepal Length')
axes[0].set_ylabel('Sepal Width')

# GMM Plot
axes[1].scatter(X_vis[:, 0], X_vis[:, 1], c=gmm_labels, cmap='viridis', edgecolor='k', s=50)
axes[1].set_title('Gaussian Mixture Model')
axes[1].set_xlabel('Sepal Length')

# Hierarchical Plot
axes[2].scatter(X_vis[:, 0], X_vis[:, 1], c=hierarchical_labels, cmap='viridis', edgecolor='k', s=50)
axes[2].set_title('Hierarchical Clustering')
axes[2].set_xlabel('Sepal Length')

plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust for suptitle
plt.show()