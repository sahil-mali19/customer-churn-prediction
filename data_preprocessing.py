"""
data_preprocessing.py
─────────────────────
Data cleaning and feature engineering for Customer Churn Prediction.
Author : Sahil Mali | MSc Business Analysis & Consulting | University of Strathclyde
"""

import pandas as pd
import numpy as np
import os


def load_data(filepath: str = None) -> pd.DataFrame:
    """Load dataset from CSV or generate synthetic data."""
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath)
        print(f"✅ Loaded real dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    else:
        print("⚠️  No CSV found — generating synthetic dataset...")
        df = _generate_synthetic_data()
    return df


def _generate_synthetic_data(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate representative synthetic Telco churn data."""
    np.random.seed(seed)
    df = pd.DataFrame({
        'customerID':       [f'CUST-{i:05d}' for i in range(n)],
        'gender':           np.random.choice(['Male', 'Female'], n),
        'SeniorCitizen':    np.random.choice([0, 1], n, p=[0.84, 0.16]),
        'Partner':          np.random.choice(['Yes', 'No'], n),
        'Dependents':       np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70]),
        'tenure':           np.random.choice(range(1, 73), n),
        'PhoneService':     np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10]),
        'MultipleLines':    np.random.choice(['Yes', 'No', 'No phone service'], n),
        'InternetService':  np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22]),
        'OnlineSecurity':   np.random.choice(['Yes', 'No', 'No internet service'], n),
        'TechSupport':      np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingTV':      np.random.choice(['Yes', 'No', 'No internet service'], n),
        'Contract':         np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.21, 0.24]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41]),
        'PaymentMethod':    np.random.choice(['Electronic check', 'Mailed check',
                                              'Bank transfer (automatic)', 'Credit card (automatic)'], n),
        'MonthlyCharges':   np.round(np.random.uniform(18.25, 118.75, n), 2),
        'TotalCharges':     np.round(np.random.uniform(18.8, 8684.8, n), 2),
    })
    # Realistic churn probabilities
    churn_prob = np.where(df['Contract'] == 'Month-to-month', 0.42,
                 np.where(df['Contract'] == 'One year', 0.12, 0.03))
    churn_prob += np.where(df['MonthlyCharges'] > 70, 0.10, 0.0)
    churn_prob += np.where(df['tenure'] < 12, 0.15, 0.0)
    churn_prob = np.clip(churn_prob, 0, 1)
    df['Churn'] = np.where(np.random.random(n) < churn_prob, 'Yes', 'No')
    print(f"✅ Synthetic data generated: {df.shape[0]} rows")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, type conversions and duplicates."""
    df = df.copy()
    df.drop_duplicates(inplace=True)
    # TotalCharges can be blank for new customers
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    print(f"✅ Data cleaned: {df.shape[0]} rows retained")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add business-meaningful derived features."""
    df = df.copy()
    df['AvgMonthlySpend']   = df['TotalCharges'] / (df['tenure'] + 1)
    df['IsNewCustomer']     = (df['tenure'] <= 12).astype(int)
    df['IsHighValue']       = (df['MonthlyCharges'] > 70).astype(int)
    df['IsMonthToMonth']    = (df['Contract'] == 'Month-to-month').astype(int)
    df['IsAutoPayment']     = df['PaymentMethod'].str.contains('automatic').astype(int)
    df['ServiceCount']      = (
        (df['PhoneService'] == 'Yes').astype(int) +
        (df['MultipleLines'] == 'Yes').astype(int) +
        (df['InternetService'] != 'No').astype(int) +
        (df['OnlineSecurity'] == 'Yes').astype(int) +
        (df['TechSupport'] == 'Yes').astype(int) +
        (df['StreamingTV'] == 'Yes').astype(int)
    )
    print(f"✅ Feature engineering complete — {df.shape[1]} total features")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables for model input."""
    df = df.copy()
    df.drop(['customerID'], axis=1, inplace=True, errors='ignore')

    # Binary encode
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        if col in df.columns:
            df[col] = df[col].map(binary_map)

    # Encode target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)

    # One-hot encode
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'TechSupport',
                'StreamingTV', 'Contract', 'PaymentMethod']
    df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], drop_first=True)
    print(f"✅ Encoding complete — {df.shape[1]} features after encoding")
    return df


def get_X_y(df: pd.DataFrame):
    """Return features X and target y."""
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    return X, y


if __name__ == '__main__':
    df = load_data('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)
    X, y = get_X_y(df)
    print(f"\n📊 Final dataset ready:")
    print(f"   Features : {X.shape[1]}")
    print(f"   Samples  : {X.shape[0]}")
    print(f"   Churn %  : {y.mean():.1%}")
