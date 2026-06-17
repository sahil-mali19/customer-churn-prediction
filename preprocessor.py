"""
preprocessor.py
===============
Feature engineering, encoding, and scaling for churn prediction.
Author: Sahil Mali | MSc Business Analysis & Consulting, Strathclyde
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class ChurnPreprocessor:
    """Full preprocessing pipeline for telecom churn data."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None

    def fit_transform(self, df: pd.DataFrame):
        """Clean, engineer features, encode, and split data."""
        df = df.copy()

        # ── 1. Drop non-informative columns
        df.drop(['customerID'], axis=1, errors='ignore', inplace=True)

        # ── 2. Fix TotalCharges (blanks → NaN → median)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

        # ── 3. Feature Engineering
        df['AvgMonthlySpend']   = df['TotalCharges'] / (df['tenure'] + 1)
        df['IsNewCustomer']     = (df['tenure'] <= 12).astype(int)
        df['IsHighValue']       = (df['MonthlyCharges'] > 70).astype(int)
        df['IsMonthToMonth']    = (df['Contract'] == 'Month-to-month').astype(int)
        df['ChargePerService']  = df['MonthlyCharges'] / (df['PhoneService'].map({'Yes':1,'No':0}) +
                                  df['InternetService'].map({'No':0,'DSL':1,'Fiber optic':2}) + 1)

        # ── 4. Encode binary target
        df['Churn'] = (df['Churn'] == 'Yes').astype(int)

        # ── 5. Encode binary features
        binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
        binary_map  = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
        for col in binary_cols:
            df[col] = df[col].map(binary_map).fillna(0)

        # ── 6. One-hot encode multi-class features
        ohe_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
                    'TechSupport', 'StreamingTV', 'Contract', 'PaymentMethod']
        df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

        # ── 7. Split features and target
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        self.feature_names = X.columns.tolist()

        # ── 8. Train/test split (stratified)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # ── 9. Scale numeric features
        X_train_s = pd.DataFrame(self.scaler.fit_transform(X_train), columns=X.columns)
        X_test_s  = pd.DataFrame(self.scaler.transform(X_test), columns=X.columns)

        print(f"✅ Preprocessing complete")
        print(f"   Training:  {X_train_s.shape[0]} records | {X_train_s.shape[1]} features")
        print(f"   Test:      {X_test_s.shape[0]} records")
        print(f"   Churn rate (train): {y_train.mean():.1%}")

        return X_train_s, X_test_s, y_train, y_test, X, y

    def transform(self, X_new: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted scaler."""
        return pd.DataFrame(self.scaler.transform(X_new), columns=self.feature_names)
