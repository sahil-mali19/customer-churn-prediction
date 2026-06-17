"""
preprocessing.py
Customer Churn Prediction — Data Preprocessing & Feature Engineering
Author: Sahil Mali | MSc Business Analysis & Consulting, University of Strathclyde
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """Load and perform initial cleaning on the Telco churn dataset."""
    df = pd.read_csv(filepath)
    print(f"✅ Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    # Fix TotalCharges (sometimes loaded as string with spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    return df


def generate_synthetic_data(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic Telco-like dataset for demo purposes.
    Mirrors the real IBM Telco churn dataset structure.
    """
    np.random.seed(seed)

    df = pd.DataFrame({
        "customerID":       [f"CUST-{i:05d}" for i in range(n)],
        "gender":           np.random.choice(["Male", "Female"], n),
        "SeniorCitizen":    np.random.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner":          np.random.choice(["Yes", "No"], n),
        "Dependents":       np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "tenure":           np.random.choice(range(1, 73), n),
        "PhoneService":     np.random.choice(["Yes", "No"], n, p=[0.90, 0.10]),
        "MultipleLines":    np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService":  np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]),
        "OnlineSecurity":   np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport":      np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV":      np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract":         np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]),
        "PaperlessBilling": np.random.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod":    np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges":   np.round(np.random.uniform(18.25, 118.75, n), 2),
        "TotalCharges":     np.round(np.random.uniform(18.8, 8684.8, n), 2),
    })

    # Realistic churn probabilities based on key drivers
    churn_prob = np.where(df["Contract"] == "Month-to-month", 0.42,
                 np.where(df["Contract"] == "One year", 0.12, 0.03))
    churn_prob += np.where(df["MonthlyCharges"] > 70, 0.10, 0.0)
    churn_prob += np.where(df["tenure"] < 12, 0.15, 0.0)
    churn_prob += np.where(df["InternetService"] == "Fiber optic", 0.05, 0.0)
    churn_prob = np.clip(churn_prob, 0, 1)
    df["Churn"] = np.where(np.random.random(n) < churn_prob, "Yes", "No")

    print(f"✅ Synthetic dataset generated: {n} records")
    print(f"   Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering transformations."""
    df = df.copy()

    # Derived features
    df["AvgMonthlySpend"]   = df["TotalCharges"] / (df["tenure"] + 1)
    df["IsNewCustomer"]     = (df["tenure"] <= 12).astype(int)
    df["IsHighValue"]       = (df["MonthlyCharges"] > 70).astype(int)
    df["IsMonthToMonth"]    = (df["Contract"] == "Month-to-month").astype(int)
    df["HasNoSecurity"]     = (df["OnlineSecurity"] == "No").astype(int)

    print(f"✅ Feature engineering complete — {df.shape[1]} total features")
    return df


def prepare_features(df: pd.DataFrame):
    """Encode, scale, and split data for ML modelling."""
    df_model = df.copy()
    df_model.drop(["customerID"], axis=1, errors="ignore", inplace=True)

    # Encode target
    df_model["Churn"] = (df_model["Churn"] == "Yes").astype(int)

    # Binary encoding
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        if col in df_model.columns:
            df_model[col] = df_model[col].map(binary_map)

    # One-hot encoding
    cat_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
                "TechSupport", "StreamingTV", "Contract", "PaymentMethod"]
    df_model = pd.get_dummies(df_model, columns=[c for c in cat_cols if c in df_model.columns],
                               drop_first=True)

    X = df_model.drop("Churn", axis=1)
    y = df_model["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_s  = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    print(f"✅ Data split complete — Train: {len(X_train)}, Test: {len(X_test)}")
    return X_train_s, X_test_s, y_train, y_test, scaler, X.columns.tolist()


if __name__ == "__main__":
    df = generate_synthetic_data()
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler, features = prepare_features(df)
    print(f"Feature count: {len(features)}")
