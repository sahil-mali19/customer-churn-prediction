"""
data_loader.py
==============
Handles data loading from CSV or generates realistic synthetic data.
Author: Sahil Mali | MSc Business Analysis & Consulting, Strathclyde
"""

import pandas as pd
import numpy as np
import os


def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load Telco Customer Churn dataset.
    Falls back to synthetic data if no file is provided.

    Args:
        filepath: Path to Kaggle CSV. Download from:
                  https://www.kaggle.com/datasets/blastchar/telco-customer-churn

    Returns:
        DataFrame with customer churn data
    """
    if filepath and os.path.exists(filepath):
        print(f"✅ Loading real dataset from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"   Shape: {df.shape}")
        return df

    print("ℹ️  No dataset found — generating synthetic data (7,043 records)...")
    return _generate_synthetic_data()


def _generate_synthetic_data(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate realistic telecom churn data matching Kaggle dataset structure."""
    np.random.seed(seed)

    contracts     = np.random.choice(['Month-to-month', 'One year', 'Two year'],
                                     n, p=[0.55, 0.21, 0.24])
    internet      = np.random.choice(['DSL', 'Fiber optic', 'No'],
                                     n, p=[0.34, 0.44, 0.22])
    monthly_chrgs = np.round(np.random.uniform(18.25, 118.75, n), 2)
    tenure        = np.random.choice(range(1, 73), n)

    df = pd.DataFrame({
        'customerID':       [f'CUST-{i:05d}' for i in range(n)],
        'gender':           np.random.choice(['Male', 'Female'], n),
        'SeniorCitizen':    np.random.choice([0, 1], n, p=[0.84, 0.16]),
        'Partner':          np.random.choice(['Yes', 'No'], n),
        'Dependents':       np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70]),
        'tenure':           tenure,
        'PhoneService':     np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10]),
        'MultipleLines':    np.random.choice(['Yes', 'No', 'No phone service'], n),
        'InternetService':  internet,
        'OnlineSecurity':   np.random.choice(['Yes', 'No', 'No internet service'], n),
        'TechSupport':      np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingTV':      np.random.choice(['Yes', 'No', 'No internet service'], n),
        'Contract':         contracts,
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41]),
        'PaymentMethod':    np.random.choice(
            ['Electronic check', 'Mailed check',
             'Bank transfer (automatic)', 'Credit card (automatic)'], n),
        'MonthlyCharges':   monthly_chrgs,
        'TotalCharges':     np.round(monthly_chrgs * tenure * np.random.uniform(0.9, 1.1, n), 2),
    })

    # Simulate churn based on known real-world drivers
    churn_prob = (
        np.where(df['Contract'] == 'Month-to-month', 0.42,
        np.where(df['Contract'] == 'One year',        0.12, 0.03))
        + np.where(df['MonthlyCharges'] > 70,  0.10, 0.0)
        + np.where(df['tenure'] < 12,          0.15, 0.0)
        + np.where(df['InternetService'] == 'Fiber optic', 0.05, 0.0)
    )
    churn_prob = np.clip(churn_prob, 0, 0.95)
    df['Churn'] = np.where(np.random.random(n) < churn_prob, 'Yes', 'No')

    print(f"   Synthetic data generated: {df.shape}")
    print(f"   Churn rate: {(df['Churn']=='Yes').mean():.1%}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df['Churn'].value_counts())
