import pandas as pd
import os
import joblib
import sys

# Ensure we can import preprocessing
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# We don't strictly need to import FeatureEngineer here if it's in the pickle, 
# but we need the class definition available in the namespace when unpickling.
from preprocessing import FeatureEngineer, get_preprocessor

def predict():
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    test_path = os.path.join(DATA_DIR, 'test.csv')
    ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
    model_path = os.path.join(ARTIFACTS_DIR, 'model.joblib')
    
    if not os.path.exists(test_path):
        print(f"Data not found at {test_path}")
        return
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    print("Loading test data...")
    df_test = pd.read_csv(test_path)
    # Store PassengerId for submission
    passenger_ids = df_test['PassengerId']
    
    print("Loading model...")
    model = joblib.load(model_path)
    
    print("Predicting...")
    predictions = model.predict(df_test)
    
    submission = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': predictions
    })
    
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    submission_path = os.path.join(OUTPUT_DIR, 'submission.csv')
    
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")

if __name__ == "__main__":
    predict()
