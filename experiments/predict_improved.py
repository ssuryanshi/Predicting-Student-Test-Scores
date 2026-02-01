import pandas as pd
import numpy as np
import joblib

def predict_improved():
    print("Loading test data...")
    X_test = pd.read_csv('X_test.csv')
    test_ids = pd.read_csv('test_ids.csv').values.ravel()

    print("Loading models...")
    models = joblib.load('improved_models.pkl')
    print(f"Loaded {len(models)} models")

    print("Generating predictions...")
    preds = np.zeros(len(X_test))
    
    for model in models:
        preds += model.predict(X_test)
    
    preds /= len(models)
    preds = np.clip(preds, 0, 100)
    
    submission = pd.DataFrame({
        'id': test_ids,
        'exam_score': preds
    })
    
    submission.to_csv('submission_improved.csv', index=False)
    print("Saved to submission_improved.csv")

if __name__ == "__main__":
    predict_improved()
