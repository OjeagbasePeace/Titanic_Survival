import pandas as pd
import numpy as np
import joblib
import os
import sys
from flask import Flask, request, jsonify, render_template

# Ensure we can import preprocessing
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import FeatureEngineer, get_preprocessor

app = Flask(__name__)

# Load model
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
model_path = os.path.join(ARTIFACTS_DIR, 'model.joblib')
model = None

if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    print(f"Warning: Model not found at {model_path}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.json
        
        # Construct DataFrame from input
        # Dictionary to map inputs to expected DataFrame columns
        # Expected: Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
        # Note: Ticket and Cabin are dropped by feature engineer but might be expected in input if we didn't drop them BEFORE FE.
        # Looking at preprocessing.py: 
        # FeatureEngineer.transform takes X. 
        # It creates Title from Name. Creates FamilySize from SibSp/Parch.
        
        # We need to construct a 'Name' string that works with: x.split(',')[1].split('.')[0].strip()
        # Let's assume input has 'Title' directly, we can synthesize a Name.
        title = data.get('Title', 'Mr')
        name = f"Doe, {title}. John"
        
        input_data = {
            'Pclass': [int(data.get('Pclass', 3))],
            'Name': [name],
            'Sex': [data.get('Sex', 'male')],
            'Age': [float(data.get('Age', 30))],
            'SibSp': [int(data.get('SibSp', 0))],
            'Parch': [int(data.get('Parch', 0))],
            'Ticket': ['0000'], # Dummy
            'Fare': [float(data.get('Fare', 10.0))],
            'Cabin': [''], # Dummy
            'Embarked': [data.get('Embarked', 'S')]
        }
        
        df = pd.DataFrame(input_data)
        
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0].max()
        
        result = {
            'survived': bool(prediction),
            'probability': float(probability)
        }
        
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
