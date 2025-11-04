# Q8_CART.py

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

# 1. Prepare Data
iris = load_iris()
X = iris.data
y = iris.target

# Split the data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# 2. Implement and Train the CART Model (Decision Tree Classifier)
# The default Decision Tree in scikit-learn uses the CART algorithm
cart_model = DecisionTreeClassifier(random_state=42)
cart_model.fit(X_train, y_train)
print("\nDecision Tree (CART) Model trained successfully.")

# 3. Prediction and Evaluation
y_pred = cart_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"CART Model Accuracy on Test Set: {accuracy * 100:.2f}%")
print("An accuracy close to 100% means the model classified the species correctly almost every time.")

# Make a single prediction example
new_data = [[5.1, 3.5, 1.4, 0.2]] # Example for the first species (Setosa)
prediction = cart_model.predict(new_data)
species_name = iris.target_names[prediction[0]]
print(f"\nPrediction for new data {new_data[0]}: Species {species_name} (Class {prediction[0]})")