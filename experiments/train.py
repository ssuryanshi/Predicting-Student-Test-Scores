import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import joblib
import os

def train_models():
    print("Loading processed data...")
    X_train = pd.read_csv('X_train.csv')
    y_train = pd.read_csv('y_train.csv').values.ravel()
    
    # K-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    cat_scores = []
    cat_models = []

    print("\nstarting Cross-Validation...")

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        # CatBoost
        cat_model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function='RMSE',
            verbose=False,
            random_seed=42,
            early_stopping_rounds=50
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        y_pred_cat = cat_model.predict(X_val)
        rmse_cat = np.sqrt(mean_squared_error(y_val, y_pred_cat))
        cat_scores.append(rmse_cat)
        cat_models.append(cat_model)
        
        print(f"Fold {fold+1} - CatBoost RMSE: {rmse_cat:.4f}")

    print(f"Average CatBoost RMSE: {np.mean(cat_scores):.4f}")

    print("Saving models...")
    joblib.dump(cat_models, 'cat_models.pkl')
    print("Models saved.")

if __name__ == "__main__":
    train_models()
