# Q9_Ensemble.py

from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

# 1. Prepare Data
iris = load_iris()
X = iris.data
y = iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("Data Split Complete.")

# 2. Implement and Train Ensemble Models

# --- A. Random Forest (Bagging) ---
# It builds multiple decision trees and merges their results
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print("\nRandom Forest Model trained successfully.")

# --- B. AdaBoost (Boosting) ---
# It builds 'weak' learners sequentially, each one correcting the mistakes of the previous one
# We use a simple Decision Tree as the base learner
base_estimator = DecisionTreeClassifier(max_depth=1)
ada_model = AdaBoostClassifier(estimator=base_estimator, n_estimators=100, random_state=42, algorithm='SAMME')
ada_model.fit(X_train, y_train)
ada_pred = ada_model.predict(X_test)
ada_accuracy = accuracy_score(y_test, ada_pred)
print("AdaBoost Model trained successfully.")


# 3. Evaluation
print("\n--- Ensemble Model Evaluation ---")
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
print(f"AdaBoost Accuracy: {ada_accuracy * 100:.2f}%")
print("Ensemble models often provide higher accuracy than single models (like the one in Q8).")