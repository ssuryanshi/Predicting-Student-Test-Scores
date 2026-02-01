# Kaggle Playground Series S6E1 - Exam Score Prediction

This repository contains the solution for the [Kaggle Playground Series Season 6, Episode 1](https://www.kaggle.com/competitions/playground-series-s6e1) competition.

**Goal:** Predict the `exam_score` of students based on various features like study hours, sleep quality, and demographics.
**Current Leaderboard Score:** 8.73 (RMSE)
**Rank:** ~2438 (Top 25%)

## 🚀 Solution Overview

The final model uses a robust **CatBoost Regressor** with the following key techniques:

*   **Target Encoding**: Applied to high-cardinality categorical features (`gender`, `course`, `study_method`) with K-Fold Cross-Validation to prevent data leakage.
*   **Feature Engineering**: Created 15+ new features including:
    *   Polynomial features (Squared terms for `study_hours`, `attendance`).
    *   Interaction terms (e.g., `study_efficiency`, `sleep_study_ratio`).
    *   Quality metrics (`total_quality`).
*   **Optimization**:
    *   Custom hyperparameter tuning (Depth=8, Learning Rate=0.02, Iterations=3000).
    *   5-Fold Cross-Validation for robust evaluation.

## 📂 Repository Structure

```
├── src/
│   └── main_solution.py   # Main script for training and prediction (Best Score)
├── experiments/           # Archives of previous attempts (Multi-seed, Simple CV)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── train.csv              # Training data (Download from Kaggle)
└── test.csv               # Test data (Download from Kaggle)
```

## 🛠️ Setup & Usage

1.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Solution**
    ```bash
    python3 src/main_solution.py
    ```
    *   This script will:
        *   Load and preprocess the data.
        *   Perform Target Encoding and Feature Engineering.
        *   Train a CatBoost model using 5-Fold Cross-Validation.
        *   Generate `submission.csv` with predictions.

## 📊 Performance

| Metric | Score | Note |
| :--- | :--- | :--- |
| **CV RMSE** | **8.765** | Average of 5 folds |
| **LB RMSE** | **8.730** | Public Leaderboard (Rank ~2438) |

## 📝 Key Insights

*   **Categorical Features**: `course` and `study_method` are strong predictors when target-encoded.
*   **Study Habits**: Interactions between `study_hours` and `class_attendance` (`study_efficiency`) provided significant signal.
*   **Model Selection**: CatBoost outperformed XGBoost and LightGBM in this dataset, especially handling categorical variables effectively.

---
*Created for Kaggle Playground S6E1*

