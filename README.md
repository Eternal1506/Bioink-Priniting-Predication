# Bioink Printability Prediction with Neural Networks

Machine learning project for predicting **cell viability (classification)** and **filament diameter (regression)** in bioink 3D printing experiments using neural networks and decision trees.

---

## 📌 Overview

This project investigates the use of supervised machine learning models to predict:

- **Cell Viability** (Binary Classification)
- **Filament Diameter** (Regression)

The dataset consists of structured experimental data (300 samples, 45 features) derived from biofabrication experiments.

The goal was to:
- Compare neural networks and decision trees
- Study the effect of activation functions
- Analyze learning rate and optimizer momentum
- Evaluate model generalization using 5-fold cross-validation

---

## 🛠 Tech Stack

- Python
- PyTorch
- Scikit-Learn
- NumPy
- Pandas
- Matplotlib

---

## 📊 Data Preprocessing

The preprocessing pipeline includes:

- Setting null temperature values to 22°C (room temperature assumption)
- Removing features with >50% missing values
- Removing non-printing instances
- KNN imputation (k=30) for remaining missing values
- One-hot encoding for categorical features
- Feature selection using Random Forest importance
- MinMax normalization for neural network stability

---

## 🧠 Models Implemented

### 1️⃣ Neural Networks (PyTorch)

Fully connected deep neural network with configurable:

- Depth and width
- Activation functions (ReLU, Tanh, Mixed)
- Adam optimizer (learning rate + β₁ momentum tuning)
- Class-weighted BCEWithLogitsLoss for imbalance handling

Experiments included:
- Learning rate comparison (0.02, 0.001, 0.0005)
- Adam momentum tuning (β₁ = 0.9 vs 0.95)
- Training duration analysis (200–1000+ epochs)
- 5-fold cross-validation evaluation

### 2️⃣ Decision Tree (Scikit-Learn)

Used as a baseline model to:
- Compare interpretability vs nonlinear capacity
- Analyze bias–variance tradeoff
- Benchmark performance against neural networks

---

## 📈 Results

### Classification (Cell Viability)

- Best cross-validated accuracy: ~66%
- Improved minority-class recall using weighted loss
- Observed precision–recall tradeoffs based on learning rate

### Regression (Filament Diameter)

- Reduced MSE from ~3500 (underfit baseline) to ~270
- ReLU significantly outperformed Tanh for regression stability
- Stronger Adam momentum improved convergence smoothness

---

## 🔍 Key Insights

- Small learning rates improved stability and generalization.
- Higher learning rates increased recall but reduced overall accuracy.
- Class imbalance required weighted loss to prevent majority collapse.
- Tanh suffered from saturation in regression tasks.
- Neural networks outperformed decision trees for nonlinear patterns but required careful tuning.
