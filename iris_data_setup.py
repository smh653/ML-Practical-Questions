# iris_data_setup.py

import pandas as pd
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target # Target (Species labels)

# Create a DataFrame for better viewing (optional, but good practice)
iris_df = pd.DataFrame(data=X, columns=iris.feature_names)
iris_df['species'] = y

print("Iris Dataset Loaded Successfully!")
print("\nFirst 5 rows of the dataset:")
print(iris_df.head())
print("\nShape of the dataset (rows, columns):", iris_df.shape)