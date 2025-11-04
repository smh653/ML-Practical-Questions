# Q7_HMM.py

# Note: hmmlearn uses integer indices for states/observations
from hmmlearn import hmm
import numpy as np

# 1. Define Model Parameters and Data
# Hidden States: Sunny (0), Cloudy (1), Rainy (2) -> n_components=3
# Observations (what we see): Happy (0), Neutral (1), Sad (2)

# Sequence of observations (what we see, e.g., how a person feels over 7 days)
# Neutral, Happy, Happy, Neutral, Sad, Neutral, Happy
observations = np.array([[1], [0], [0], [1], [2], [1], [0]]) 

# 2. Initialize and Train the HMM Model
# GaussianHMM is suitable for continuous data, but MultinomialHMM is better for discrete states like ours
model = hmm.MultinomialHMM(n_components=3, n_iter=100)

# The fit method requires the sequence and its length
model.fit(observations, [len(observations)])
print("HMM model trained successfully.")

# 3. Prediction: Finding the most likely sequence of *hidden states* (weather)
# We use the Viterbi algorithm for this
log_prob, hidden_states = model.decode(observations)

# Map the integer states back to labels
state_map = {0: "Sunny", 1: "Cloudy", 2: "Rainy"}
observation_map = {0: "Happy", 1: "Neutral", 2: "Sad"}

# Convert integer predictions to human-readable labels
predicted_weather = [state_map[state] for state in hidden_states]
actual_observations = [observation_map[obs[0]] for obs in observations]

print("\n--- HMM Prediction Results ---")
print(f"Observations (what we saw): {actual_observations}")
print(f"Predicted Hidden States (weather): {predicted_weather}")
print("\nThe model predicted the most likely weather sequence that could generate these feelings.")