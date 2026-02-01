import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_improved():
    print("Loading processed data...")
    X_train = pd.read_csv('X_train.csv')
    y_train = pd.read_csv('y_train.csv').values.ravel()
    
    # Multi-seed and multi-depth ensembling
    seeds = [42, 123, 456, 789, 2024]
    depths = [6, 7, 8]
    
    all_models = []
    all_scores = []
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print(f"\nTraining {len(seeds)} seeds x {len(depths)} depths x 5 folds = {len(seeds)*len(depths)*5} models")
    
    for seed in seeds:
        for depth in depths:
            fold_scores = []
            fold_models = []
            
            for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]
                
                model = CatBoostRegressor(
                    iterations=2000,
                    learning_rate=0.03,
                    depth=depth,
                    l2_leaf_reg=3,
                    subsample=0.8,
                    colsample_bylevel=0.8,
                    loss_function='RMSE',
                    verbose=False,
                    random_seed=seed,
                    early_stopping_rounds=100
                )
                model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                fold_scores.append(rmse)
                fold_models.append(model)
            
            avg_rmse = np.mean(fold_scores)
            all_scores.append(avg_rmse)
            all_models.extend(fold_models)
            print(f"Seed {seed}, Depth {depth}: RMSE = {avg_rmse:.4f}")
    
    print(f"\nOverall Average RMSE: {np.mean(all_scores):.4f}")
    print(f"Best Config RMSE: {min(all_scores):.4f}")
    print(f"Total models: {len(all_models)}")
    
    joblib.dump(all_models, 'improved_models.pkl')
    print("Models saved to improved_models.pkl")

if __name__ == "__main__":
    train_improved()
