import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def target_encode(train_df, test_df, col, target, n_splits=5):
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
    
    # Target encoding
    cat_cols = ['gender', 'course', 'study_method']
    print("Target encoding...")
    for col in cat_cols:
        train_enc, test_enc = target_encode(train_df, test_df, col, 'exam_score')
        train_df[f'{col}_te'] = train_enc
        test_df[f'{col}_te'] = test_enc
    
    # Aggressive feature engineering
    print("Feature engineering...")
    for df in [train_df, test_df]:
        df['study_efficiency'] = df['study_hours'] * df['class_attendance'] / 100
        df['sleep_study_ratio'] = df['sleep_hours'] / (df['study_hours'] + 0.1)
        df['total_quality'] = df['sleep_quality'] + df['facility_rating']
        df['difficulty_adj'] = df['study_hours'] / (df['exam_difficulty'] + 1)
        df['study_hours_sq'] = df['study_hours'] ** 2
        df['attendance_sq'] = df['class_attendance'] ** 2
        df['sleep_hours_sq'] = df['sleep_hours'] ** 2
        df['age_study'] = df['age'] * df['study_hours']
        df['age_attendance'] = df['age'] * df['class_attendance']
        df['sleep_quality_hours'] = df['sleep_quality'] * df['sleep_hours']
        df['study_internet'] = df['study_hours'] * df['internet_access']
        df['attendance_internet'] = df['class_attendance'] * df['internet_access']
        df['quality_difficulty'] = df['total_quality'] - df['exam_difficulty']
        df['study_sleep_product'] = df['study_hours'] * df['sleep_hours']
        df['study_per_age'] = df['study_hours'] / df['age']
        df['sleep_per_age'] = df['sleep_hours'] / df['age']
    
    # One-hot encode
    train_df = pd.get_dummies(train_df, columns=cat_cols, drop_first=True, dtype=int)
    test_df = pd.get_dummies(test_df, columns=cat_cols, drop_first=True, dtype=int)
    
    # Prepare features
    drop_cols = ['id', 'exam_score'] if 'exam_score' in train_df.columns else ['id']
    X = train_df.drop(drop_cols, axis=1)
    X_test = test_df.drop(['id'], axis=1)
    
    for col in X.columns:
        if col not in X_test.columns:
            X_test[col] = 0
    X_test = X_test[X.columns]
    
    print(f"Features: {X.shape[1]}")
    
    # Diverse CatBoost configurations
    configs = [
        {'depth': 6, 'lr': 0.03, 'l2': 1},
        {'depth': 7, 'lr': 0.025, 'l2': 2},
        {'depth': 8, 'lr': 0.02, 'l2': 3},
        {'depth': 9, 'lr': 0.015, 'l2': 2},
        {'depth': 10, 'lr': 0.01, 'l2': 1},
    ]
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    all_models = []
    all_cv_preds = np.zeros(len(X))
    config_scores = []
    
    print(f"\nTraining {len(configs)} configs x 5 folds = {len(configs)*5} models...")
    
    for cfg_idx, cfg in enumerate(configs):
        fold_models = []
        fold_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = target[train_idx], target[val_idx]
            
            model = CatBoostRegressor(
                iterations=3000,
                learning_rate=cfg['lr'],
                depth=cfg['depth'],
                l2_leaf_reg=cfg['l2'],
                subsample=0.8,
                colsample_bylevel=0.8,
                loss_function='RMSE',
                verbose=False,
                random_seed=42 + fold,
                early_stopping_rounds=200
            )
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
            
            pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, pred))
            fold_scores.append(rmse)
            fold_models.append(model)
        
        avg_score = np.mean(fold_scores)
        config_scores.append(avg_score)
        all_models.extend(fold_models)
        print(f"Config {cfg_idx+1} (depth={cfg['depth']}, lr={cfg['lr']}): RMSE = {avg_score:.5f}")
    
    print(f"\nBest config RMSE: {min(config_scores):.5f}")
    print(f"Total models: {len(all_models)}")
    
    # Predict with all models
    print("Generating predictions...")
    preds = np.zeros(len(X_test))
    for model in all_models:
        preds += model.predict(X_test)
    preds /= len(all_models)
    preds = np.clip(preds, 0, 100)
    
    submission = pd.DataFrame({'id': test_ids, 'exam_score': preds})
    submission.to_csv('submission_v3.csv', index=False)
    print("Saved to submission_v3.csv")

if __name__ == "__main__":
    main()
