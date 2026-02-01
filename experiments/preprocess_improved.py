import pandas as pd
import numpy as np
import os

def preprocess_improved():
    train_path = 'train.csv'
    test_path = 'test.csv'

    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target = train_df['exam_score']
    test_ids = test_df['id']
    
    train_df = train_df.drop(['exam_score'], axis=1)
    train_df['is_train'] = 1
    test_df['is_train'] = 0
    
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    
    print("Feature Engineering...")
    
    # Ordinal Encoding
    ordinal_mappings = {
        'sleep_quality': {'poor': 0, 'average': 1, 'good': 2},
        'facility_rating': {'low': 0, 'medium': 1, 'high': 2},
        'exam_difficulty': {'easy': 0, 'moderate': 1, 'hard': 2},
        'internet_access': {'no': 0, 'yes': 1}
    }
    
    for col, mapping in ordinal_mappings.items():
        df[col] = df[col].map(mapping).fillna(-1)

    # NEW: More feature engineering
    df['study_efficiency'] = df['study_hours'] * (df['class_attendance'] / 100)
    df['sleep_study_ratio'] = df['sleep_hours'] / (df['study_hours'] + 0.1)
    df['age_study_interaction'] = df['age'] * df['study_hours']
    df['attendance_sleep_product'] = df['class_attendance'] * df['sleep_hours']
    df['total_effort'] = df['study_hours'] + df['class_attendance'] / 10
    df['quality_score'] = df['sleep_quality'] + df['facility_rating']
    df['difficulty_adjusted_study'] = df['study_hours'] / (df['exam_difficulty'] + 1)
    
    # Polynomial features for key columns
    df['study_hours_sq'] = df['study_hours'] ** 2
    df['attendance_sq'] = df['class_attendance'] ** 2
    
    # One-Hot Encoding
    categorical_cols = ['gender', 'course', 'study_method']
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    
    df = df.drop(['id'], axis=1)
    
    train_processed = df[df['is_train'] == 1].drop(['is_train'], axis=1)
    test_processed = df[df['is_train'] == 0].drop(['is_train'], axis=1)
    
    print(f"Processed Train Shape: {train_processed.shape}")
    print(f"Processed Test Shape: {test_processed.shape}")
    
    return train_processed, target, test_processed, test_ids

if __name__ == "__main__":
    X_train, y_train, X_test, test_ids = preprocess_improved()
    
    print("Saving processed data...")
    X_train.to_csv('X_train.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    X_test.to_csv('X_test.csv', index=False)
    test_ids.to_csv('test_ids.csv', index=False)
    print("Done.")
