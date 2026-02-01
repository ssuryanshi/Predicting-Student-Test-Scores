import pandas as pd
import numpy as np
import joblib
import os

def generate_predictions():
    print("Loading test data...")
    if os.path.exists('X_test.csv'):
        X_test = pd.read_csv('X_test.csv')
        test_ids = pd.read_csv('test_ids.csv').values.ravel()
    else:
        # Fallback if intermediate files are missing (shouldn't happen)
        print("Processed files not found. Re-running necessary parts (mock).")
        return

    print("Loading models...")
    try:
        cat_models = joblib.load('cat_models.pkl')
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    print("Generating predictions...")
    
    # Average predictions across all folds
    cat_preds = np.zeros(len(X_test))
    
    for model in cat_models:
        cat_preds += model.predict(X_test)
    
    cat_preds /= len(cat_models)
    
    # Final predictions (just CatBoost for now)
    final_preds = cat_preds
    
    # Clip predictions to 0-100 just in case
    final_preds = np.clip(final_preds, 0, 100)
    
    submission = pd.DataFrame({
        'id': test_ids,
        'exam_score': final_preds
    })
    
    print("Saving submission...")
    submission.to_csv('submission.csv', index=False)
    print("Done. Saved to submission.csv")

if __name__ == "__main__":
    generate_predictions()
