import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Ensure we can import preprocessing
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import FeatureEngineer, get_preprocessor

def train():
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    train_path = os.path.join(DATA_DIR, 'train.csv')
    
    if not os.path.exists(train_path):
        print(f"Data not found at {train_path}")
        return

    df = pd.read_csv(train_path)
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define model
    model = Pipeline(steps=[
        ('fe', FeatureEngineer()),
        ('preprocessor', get_preprocessor()),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    print("Evaluating...")
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred))
    
    # Save model
    ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    model_path = os.path.join(ARTIFACTS_DIR, 'model.joblib')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()
