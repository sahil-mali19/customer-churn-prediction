"""
Customer Churn Predictor — Modular ML Pipeline
================================================
Author  : Sahil Mali
MSc Business Analysis & Consulting | University of Strathclyde
GitHub  : github.com/sahilmali/customer-churn-prediction

Usage:
    python churn_predictor.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    ConfusionMatrixDisplay, roc_curve
)

# ─────────────────────────────────────────────
#  1.  DATA GENERATION / LOADING
# ─────────────────────────────────────────────

def generate_telco_data(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic Telco churn data that mirrors the IBM Kaggle dataset.
    Replace this function body with:
        return pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    once you have downloaded the real dataset.
    """
    rng = np.random.default_rng(seed)

    contract  = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    charges   = np.round(rng.uniform(18.25, 118.75, n), 2)
    tenure    = rng.integers(1, 73, n)

    base_prob = np.where(contract == "Month-to-month", 0.42,
                np.where(contract == "One year",       0.12, 0.03))
    base_prob += np.where(charges > 70,   0.10, 0.0)
    base_prob += np.where(tenure  < 12,   0.15, 0.0)
    base_prob  = np.clip(base_prob, 0, 1)

    df = pd.DataFrame({
        "customerID"      : [f"CUST-{i:05d}" for i in range(n)],
        "gender"          : rng.choice(["Male", "Female"], n),
        "SeniorCitizen"   : rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner"         : rng.choice(["Yes", "No"], n),
        "Dependents"      : rng.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "tenure"          : tenure,
        "Contract"        : contract,
        "MonthlyCharges"  : charges,
        "TotalCharges"    : np.round(tenure * charges * rng.uniform(0.8, 1.2, n), 2),
        "InternetService" : rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]),
        "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod"   : rng.choice([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "TechSupport"     : rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineSecurity"  : rng.choice(["Yes", "No", "No internet service"], n),
        "Churn"           : np.where(rng.random(n) < base_prob, "Yes", "No"),
    })
    return df


# ─────────────────────────────────────────────
#  2.  PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """Clean, encode, and engineer features. Returns X, y, feature names."""
    data = df.copy()
    data.drop("customerID", axis=1, inplace=True)

    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"].fillna(data["TotalCharges"].median(), inplace=True)

    # Feature engineering
    data["AvgMonthlySpend"] = data["TotalCharges"] / (data["tenure"] + 1)
    data["IsNewCustomer"]   = (data["tenure"] <= 12).astype(int)
    data["IsHighValue"]     = (data["MonthlyCharges"] > 70).astype(int)
    data["IsMonthToMonth"]  = (data["Contract"] == "Month-to-month").astype(int)

    # Target
    y = (data.pop("Churn") == "Yes").astype(int)

    # Binary encoding
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in ["gender", "Partner", "Dependents", "PaperlessBilling"]:
        data[col] = data[col].map(binary_map)

    # One-hot encoding
    cat_cols = ["InternetService", "Contract", "PaymentMethod", "TechSupport", "OnlineSecurity"]
    data = pd.get_dummies(data, columns=cat_cols, drop_first=True)

    return data.values, y.values, list(data.columns)


# ─────────────────────────────────────────────
#  3.  MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────

def train_and_evaluate(X, y, feature_names):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_tr)
    X_te_s   = scaler.transform(X_te)

    models = {
        "Logistic Regression" : LogisticRegression(random_state=42, max_iter=500),
        "Random Forest"       : RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=150, random_state=42),
    }

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON — Customer Churn Prediction")
    print("=" * 60)
    print(f"{'Model':<26} {'Accuracy':>10} {'AUC-ROC':>10} {'CV-AUC':>10}")
    print("-" * 60)

    best_model, best_auc = None, 0
    results = {}

    for name, model in models.items():
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        y_prob = model.predict_proba(X_te_s)[:, 1]

        acc  = accuracy_score(y_te, y_pred)
        auc  = roc_auc_score(y_te, y_prob)
        cv   = cross_val_score(model, X_tr_s, y_tr, cv=5, scoring="roc_auc").mean()
        results[name] = (acc, auc, cv, model, y_pred, y_prob)

        print(f"{name:<26} {acc:>9.1%} {auc:>10.3f} {cv:>10.3f}")

        if auc > best_auc:
            best_auc, best_model = auc, (name, model, y_pred, y_prob)

    print("-" * 60)
    bname, bmodel, bp, bprob = best_model
    print(f"\n✅  Best Model: {bname}  (AUC = {best_auc:.3f})\n")
    print(classification_report(y_te, bp, target_names=["Retained", "Churned"]))

    _plot_evaluation(y_te, bp, bprob, bname, bmodel, feature_names, X_te_s)
    return scaler, bmodel


def _plot_evaluation(y_te, y_pred, y_prob, model_name, model, feature_names, X_te_s):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Model Evaluation — {model_name}", fontsize=13, fontweight="bold", color="#1A3C6E")

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_te, y_pred, ax=axes[0], colorbar=False,
        cmap="Blues", display_labels=["Retained", "Churned"])
    axes[0].set_title("Confusion Matrix", fontweight="bold")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    auc = roc_auc_score(y_te, y_prob)
    axes[1].plot(fpr, tpr, color="#1A3C6E", lw=2.5, label=f"AUC = {auc:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    axes[1].fill_between(fpr, tpr, alpha=0.10, color="#1A3C6E")
    axes[1].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axes[1].legend()

    # Feature Importance
    if hasattr(model, "feature_importances_"):
        fi = pd.Series(model.feature_importances_, index=feature_names)
        fi.sort_values().tail(15).plot(kind="barh", ax=axes[2], color="#2E75B6")
        axes[2].set_title("Top 15 Feature Importances", fontweight="bold")

    plt.tight_layout()
    plt.savefig("reports/model_evaluation.png", dpi=150, bbox_inches="tight")
    print("📊  Chart saved → reports/model_evaluation.png")
    plt.show()


# ─────────────────────────────────────────────
#  4.  BUSINESS STRATEGY OUTPUT
# ─────────────────────────────────────────────

def retention_strategy(df: pd.DataFrame, scaler, model):
    import os
    from sklearn.preprocessing import StandardScaler

    X_raw, y_raw, feat = preprocess(df)
    X_scaled = scaler.transform(X_raw)
    probs = model.predict_proba(X_scaled)[:, 1]

    df2 = df.copy()
    df2["ChurnProbability"] = probs
    df2["RiskSegment"] = pd.cut(
        probs, bins=[0, 0.30, 0.60, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"])

    avg_rev      = df2["MonthlyCharges"].mean()
    high_risk_n  = (df2["RiskSegment"] == "High Risk").sum()
    rev_at_risk  = high_risk_n * avg_rev * 24      # 2-year LTV

    print("\n" + "=" * 60)
    print("       BUSINESS RETENTION STRATEGY SUMMARY")
    print("=" * 60)
    print(f"\n{'Risk Segment':<18} {'Count':>8}   {'% of Base':>10}")
    print("-" * 40)
    for seg in ["High Risk", "Medium Risk", "Low Risk"]:
        cnt = (df2["RiskSegment"] == seg).sum()
        pct = cnt / len(df2)
        print(f"{seg:<18} {cnt:>8,}   {pct:>9.1%}")

    print(f"\n💰  Revenue at risk (High Risk, 24-month LTV): ${rev_at_risk:>12,.0f}")
    print(f"    Customers at risk:  {high_risk_n:,}")
    print(f"    Avg monthly charge: ${avg_rev:.2f}")
    print(f"\n✅  Projected savings if 18% retained: ${rev_at_risk * 0.18:,.0f}")

    print("\n📋  Recommended Actions:")
    print("  HIGH RISK  → Personal outreach + 15% loyalty discount + contract upgrade offer")
    print("  MED RISK   → Email nurture sequence + bundle promotion")
    print("  LOW RISK   → Rewards programme + referral scheme")

    os.makedirs("reports", exist_ok=True)
    df2[["customerID", "MonthlyCharges", "tenure", "Contract",
         "ChurnProbability", "RiskSegment"]].to_csv(
        "reports/churn_risk_scores.csv", index=False)
    print("\n📁  Risk scores exported → reports/churn_risk_scores.csv")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    os.makedirs("reports", exist_ok=True)

    print("🔄  Loading data...")
    df = generate_telco_data()
    print(f"    Rows: {len(df):,}  |  Churn rate: {(df['Churn']=='Yes').mean():.1%}")

    print("\n🔄  Preprocessing...")
    X, y, feat = preprocess(df)

    print("\n🔄  Training models...")
    scaler, best_model = train_and_evaluate(X, y, feat)

    print("\n🔄  Generating retention strategy...")
    retention_strategy(df, scaler, best_model)

    print("\n🎉  Done! Check /reports for all outputs.")
