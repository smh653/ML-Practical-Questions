🤖 ML Practical Questions: Advanced Experiments (Q5 - Q9)

This repository contains the Python implementations for a series of advanced machine learning practical experiments, focusing on unsupervised learning, dimensionality reduction, sequential modeling, and ensemble methods.

The code is structured into separate folders for clarity, aligning with the experiment numbers specified in the practice list.

## 📁 Repository Structure

The project is organized by experiment number:

```

ML\_Practice\_Experiments/
├── README.md
├── requirements.txt
├── Q5\_Clustering/     \# K-Means, GMM, Hierarchical Clustering
├── Q6\_PCA/            \# Principal Component Analysis
├── Q7\_HMM/            \# Hidden Markov Models (HMM)
├── Q8\_CART/           \# CART (Decision Tree) Categorization
└── Q9\_Ensemble/       \# Random Forest and AdaBoost Classification

````

## 📊 Datasets Used

| Experiment | Algorithm Focus | Dataset Used | Notes |
| :---: | :--- | :--- | :--- |
| **Q5, Q6, Q8, Q9** | Clustering, PCA, Classification | **Iris Dataset** | Loaded directly using `sklearn.datasets`. |
| **Q7** | Sequential Prediction (HMM) | **Synthetic Data** | Simple sequence of observable states generated for demonstration, as the Iris dataset is non-sequential. |

## 🚀 How to Run the Experiments

### 1. Clone the Repository

First, use Git to download the repository to your local machine:

```bash
git clone [https://github.com/smh653/ML-Practical-Questions.git](https://github.com/smh653/ML-Practical-Questions.git)
cd ML-Practical-Questions
````

# 2\. Set up the Environment

All necessary Python libraries are listed in the `requirements.txt` file. You can install them using `pip`:

```bash
pip install -r requirements.txt
```

### 3\. Run the Code

Navigate into the desired experiment folder and run the Python script.

**Example: Running Question 6 (PCA)**

```bash
cd Q6_PCA
python Q6_PCA.py
```

-----

## 🔬 Experiment Highlights

| Folder | Experiment Title | Key Output/Function |
| :--- | :--- | :--- |
| **Q5\_Clustering** | Unsupervised Categorization | Implements K-Means, GMM, and Agglomerative Clustering. Outputs a visualization (`OUTPUT.png`) comparing the results. |
| **Q6\_PCA** | Dimensionality Reduction | Uses PCA to reduce the 4 features of the Iris dataset to 2 Principal Components. Outputs the variance ratio and a 2D scatter plot (`OUTPUT.png`). |
| **Q7\_HMM** | Sequential Prediction | Trains an HMM model to predict hidden states (e.g., "weather") based on observed sequences (e.g., "feelings"). |
| **Q8\_CART** | Decision Tree | Implements a **CART (Decision Tree Classifier)** to categorize the Iris species and reports the model's accuracy. |
| **Q9\_Ensemble** | Ensemble Classification | Implements **Random Forest** (Bagging) and **AdaBoost** (Boosting) models and compares their classification accuracy. |
