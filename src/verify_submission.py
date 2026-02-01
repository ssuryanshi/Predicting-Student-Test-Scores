import pandas as pd
import numpy as np
import sys

def verify_submission():
    print("Verifying submission.csv...")
    try:
        sub = pd.read_csv('submission.csv')
    except FileNotFoundError:
        print("submission.csv not found!")
        sys.exit(1)
        
    # Check shape
    expected_rows = 270000
    if sub.shape[0] != expected_rows:
        print(f"ERROR: Expected {expected_rows} rows, got {sub.shape[0]}")
        sys.exit(1)
        
    if sub.shape[1] != 2:
        print(f"ERROR: Expected 2 columns, got {sub.shape[1]}")
        sys.exit(1)
        
    # Check columns
    expected_cols = ['id', 'exam_score']
    if list(sub.columns) != expected_cols:
        print(f"ERROR: Expected columns {expected_cols}, got {list(sub.columns)}")
        sys.exit(1)
        
    # Check nulls
    if sub.isnull().any().any():
        print("ERROR: Found null values in submission!")
        sys.exit(1)
        
    # Check range
    min_score = sub['exam_score'].min()
    max_score = sub['exam_score'].max()
    print(f"Score Range: {min_score} - {max_score}")
    
    if min_score < 0 or max_score > 100:
        print("WARNING: Scores out of range [0, 100] found!")
    
    print("SUCCESS: Submission file looks valid.")

if __name__ == "__main__":
    verify_submission()
