import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os

def preprocess_data():
    # Load data
    train_path = '../train.csv' # Assuming script is running from src/ or we adjust path
    test_path = '../test.csv'
    
    # Adjust paths if we are running from root
    if not os.path.exists(train_path):
        train_path = 'train.csv'
        test_path = 'test.csv'

    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Combine for consistent encoding
    train_df['is_train'] = 1
    test_df['is_train'] = 0
    
    # Save target and id
    target = train_df['exam_score']
    train_ids = train_df['id']
    test_ids = test_df['id']
    
    # Drop target from combined df
    train_df = train_df.drop(['exam_score'], axis=1)
    
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    
    print("Feature Engineering...")
    
    # Ordinal Encoding Mappings
    ordinal_mappings = {
        'sleep_quality': {'poor': 0, 'average': 1, 'good': 2},
        'facility_rating': {'low': 0, 'medium': 1, 'high': 2},
        'exam_difficulty': {'easy': 0, 'moderate': 1, 'hard': 2},
        'internet_access': {'no': 0, 'yes': 1}
    }
    
    for col, mapping in ordinal_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            # Fill any missing mapped values (though EDA showed none, good practice)
            df[col] = df[col].fillna(-1) 

    # Key differences or interactions
    # Example: Study efficiency
    df['study_efficiency'] = df['study_hours'] * (df['class_attendance'] / 100)
    
    # One-Hot Encoding
    categorical_cols = ['gender', 'course', 'study_method']
    print(f"One-hot encoding: {categorical_cols}")
    
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    
    # Drop ID
    df = df.drop(['id'], axis=1)
    
    # Split back
    train_processed = df[df['is_train'] == 1].drop(['is_train'], axis=1)
    test_processed = df[df['is_train'] == 0].drop(['is_train'], axis=1)
    
    # Add target back to train for correlation check or convenience, 
    # but usually we keep X and y separate. Let's return X_train, y_train, X_test
    
    print(f"Processed Train Shape: {train_processed.shape}")
    print(f"Processed Test Shape: {test_processed.shape}")
    
    return train_processed, target, test_processed, train_ids, test_ids

if __name__ == "__main__":
    X_train, y_train, X_test, train_ids, test_ids = preprocess_data()
    
    # Save processed files for training
    print("Saving processed data...")
    X_train.to_csv('X_train.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    X_test.to_csv('X_test.csv', index=False)
    
    # Save IDs just in case
    train_ids.to_csv('train_ids.csv', index=False)
    test_ids.to_csv('test_ids.csv', index=False)
    
    print("Done.")
