# Q6_PCA.py

from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd

# 1. Prepare Data
iris = load_iris()
X = iris.data
y = iris.target

# PCA works best when data is standardized (mean=0, variance=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data Scaled Successfully.")

# 2. Perform PCA
# We want to reduce 4 dimensions to 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"Original shape: {X.shape}")
print(f"Transformed shape after PCA: {X_pca.shape}")

# 3. Analyze and Visualize Results
# The explained variance tells us how much info is retained
print(f"\nExplained Variance Ratio for each component: {pca.explained_variance_ratio_}")
print(f"Total Explained Variance (first 2 components): {sum(pca.explained_variance_ratio_):.2f}")

# Create a DataFrame for visualization
pca_df = pd.DataFrame(data=X_pca, columns=['Principal Component 1', 'Principal Component 2'])
pca_df['Target'] = y

# Plotting the PCA results
plt.figure(figsize=(8, 6))
scatter = plt.scatter(pca_df['Principal Component 1'], pca_df['Principal Component 2'], c=pca_df['Target'], cmap='viridis', edgecolor='k', s=50)

# Add legend
legend1 = plt.legend(*scatter.legend_elements(), title="Species")
plt.gca().add_artist(legend1)

plt.title('PCA of Iris Dataset (2 Components)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.show()