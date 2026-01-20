import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        # Title Extraction
        X['Title'] = X['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
        rare_titles = ['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
        X['Title'] = X['Title'].replace(rare_titles, 'Rare')
        X['Title'] = X['Title'].replace(['Mlle', 'Ms'], 'Miss')
        X['Title'] = X['Title'].replace('Mme', 'Mrs')
        
        # Family Size
        X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
        X['IsAlone'] = (X['FamilySize'] == 1).astype(int)
        
        # Drop unused columns (Name, Ticket, Cabin can be complex, dropping for base model)
        # Note: We keep columns needed for ColumnTransformer
        return X

def get_preprocessor():
    numeric_features = ['Age', 'Fare', 'FamilySize']
    categorical_features = ['Embarked', 'Sex', 'Title', 'Pclass', 'IsAlone']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def load_and_preprocess(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    y_train = df_train['Survived']
    X_train = df_train.drop('Survived', axis=1)
    X_test = df_test # Test set doesn't have Survived usually (Kaggle), or checks file
    
    # Feature Engineering
    fe = FeatureEngineer()
    X_train = fe.transform(X_train)
    X_test = fe.transform(X_test)
    
    return X_train, y_train, X_test
