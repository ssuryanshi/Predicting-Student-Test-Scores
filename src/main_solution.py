import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def target_encode(train_df, test_df, col, target, n_splits=5):
    """Target encoding with CV to avoid leakage"""
    train_enc = np.zeros(len(train_df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    for train_idx, val_idx in kf.split(train_df):
        means = train_df.iloc[train_idx].groupby(col)[target].mean()
        train_enc[val_idx] = train_df.iloc[val_idx][col].map(means).fillna(train_df[target].mean())
    
    global_means = train_df.groupby(col)[target].mean()
    test_enc = test_df[col].map(global_means).fillna(train_df[target].mean())
    
    return train_enc, test_enc

def main():
    print("Loading data...")
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    target = train_df['exam_score'].values
    test_ids = test_df['id'].values
    
    # Ordinal encoding
    ordinal_maps = {
        'sleep_quality': {'poor': 0, 'average': 1, 'good': 2},
        'facility_rating': {'low': 0, 'medium': 1, 'high': 2},
        'exam_difficulty': {'easy': 0, 'moderate': 1, 'hard': 2},
        'internet_access': {'no': 0, 'yes': 1}
    }
    
    for col, mapping in ordinal_maps.items():
        train_df[col] = train_df[col].map(mapping)
        test_df[col] = test_df[col].map(mapping)
    
    # Target encoding for high cardinality categoricals
    cat_cols = ['gender', 'course', 'study_method']
    print("Target encoding...")
    for col in cat_cols:
        train_enc, test_enc = target_encode(train_df, test_df, col, 'exam_score')
        train_df[f'{col}_te'] = train_enc
        test_df[f'{col}_te'] = test_enc
    
    # Feature engineering
    for df in [train_df, test_df]:
        df['study_efficiency'] = df['study_hours'] * df['class_attendance'] / 100
        df['sleep_study_ratio'] = df['sleep_hours'] / (df['study_hours'] + 0.1)
        df['total_quality'] = df['sleep_quality'] + df['facility_rating']
        df['study_hours_sq'] = df['study_hours'] ** 2
        df['attendance_sq'] = df['class_attendance'] ** 2
        df['difficulty_adj'] = df['study_hours'] / (df['exam_difficulty'] + 1)
    
    # One-hot encode
    train_df = pd.get_dummies(train_df, columns=cat_cols, drop_first=True, dtype=int)
    test_df = pd.get_dummies(test_df, columns=cat_cols, drop_first=True, dtype=int)
    
    # Prepare features
    drop_cols = ['id', 'exam_score'] if 'exam_score' in train_df.columns else ['id']
    X = train_df.drop(drop_cols, axis=1)
    X_test = test_df.drop(['id'], axis=1)
    
    # Align columns
    for col in X.columns:
        if col not in X_test.columns:
            X_test[col] = 0
    X_test = X_test[X.columns]
    
    print(f"Features: {X.shape[1]}")
    
    # Training with optimized hyperparameters
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    models = []
    scores = []
    
    print("Training optimized CatBoost...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = target[train_idx], target[val_idx]
        
        model = CatBoostRegressor(
            iterations=3000,
            learning_rate=0.02,
            depth=8,
            l2_leaf_reg=1,
            subsample=0.8,
            colsample_bylevel=0.8,
            min_child_samples=20,
            loss_function='RMSE',
            verbose=False,
            random_seed=42 + fold,
            early_stopping_rounds=200
        )
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        
        pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, pred))
        scores.append(rmse)
        models.append(model)
        print(f"Fold {fold+1}: RMSE = {rmse:.5f}")
    
    print(f"\nMean CV RMSE: {np.mean(scores):.5f}")
    
    # Predict
    print("Generating predictions...")
    preds = np.zeros(len(X_test))
    for model in models:
        preds += model.predict(X_test)
    preds /= len(models)
    preds = np.clip(preds, 0, 100)
    
    # Save
    submission = pd.DataFrame({'id': test_ids, 'exam_score': preds})
    submission.to_csv('submission.csv', index=False)
    print("Saved to submission.csv")


if __name__ == "__main__":
    main()
