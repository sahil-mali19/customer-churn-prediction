"""
strategy.py
Customer Churn Prediction — Business Retention Strategy Engine
Author: Sahil Mali | MSc Business Analysis & Consulting, University of Strathclyde
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def score_customers(df_original, model, scaler, feature_cols):
    """Apply churn model to score all customers."""
    from preprocessing import engineer_features, prepare_features

    df = engineer_features(df_original.copy())
    df_model = df.copy()
    df_model.drop(["customerID"], axis=1, errors="ignore", inplace=True)
    df_model["Churn"] = (df_model["Churn"] == "Yes").astype(int)

    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        if col in df_model.columns:
            df_model[col] = df_model[col].map(binary_map)

    cat_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
                "TechSupport", "StreamingTV", "Contract", "PaymentMethod"]
    df_model = pd.get_dummies(df_model, columns=[c for c in cat_cols if c in df_model.columns],
                               drop_first=True)

    # Align columns with training features
    for col in feature_cols:
        if col not in df_model.columns:
            df_model[col] = 0
    df_model = df_model[feature_cols]

    probs = model.predict_proba(scaler.transform(df_model))[:, 1]
    return probs


def segment_customers(df, churn_probs):
    """Segment customers into Low / Medium / High risk buckets."""
    df = df.copy()
    df["ChurnProbability"] = churn_probs
    df["RiskScore"]        = (churn_probs * 100).round(1)
    df["RiskSegment"]      = pd.cut(
        df["ChurnProbability"],
        bins=[0, 0.30, 0.60, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    return df


def get_retention_actions(risk_segment: str) -> dict:
    """Return recommended retention actions for each risk segment."""
    actions = {
        "High Risk": {
            "priority":  "🔴 IMMEDIATE",
            "actions": [
                "Personal outreach call within 24 hours",
                "Offer 15% loyalty discount for contract upgrade",
                "Assign dedicated account manager",
                "Provide free premium feature trial (30 days)",
                "Priority tech support access"
            ],
            "estimated_cost_per_customer": "$45",
            "expected_retention_rate":     "62%"
        },
        "Medium Risk": {
            "priority":  "🟡 WITHIN 7 DAYS",
            "actions": [
                "Automated email nurture sequence (3 touchpoints)",
                "Personalised bundle upgrade offer",
                "Product usage tips & feature education campaign",
                "Loyalty points bonus activation",
                "Annual plan comparison with savings calculator"
            ],
            "estimated_cost_per_customer": "$18",
            "expected_retention_rate":     "44%"
        },
        "Low Risk": {
            "priority":  "🟢 STANDARD",
            "actions": [
                "Enrol in loyalty rewards programme",
                "Referral programme invitation",
                "Quarterly satisfaction survey",
                "Service anniversary recognition message",
                "Cross-sell complementary services"
            ],
            "estimated_cost_per_customer": "$5",
            "expected_retention_rate":     "92%"
        }
    }
    return actions.get(risk_segment, {})


def calculate_roi(df_scored):
    """Calculate projected ROI from retention programme."""
    avg_monthly  = df_scored["MonthlyCharges"].mean()
    avg_lifetime = 24  # assumed months

    summary = []
    for segment in ["High Risk", "Medium Risk", "Low Risk"]:
        seg_df   = df_scored[df_scored["RiskSegment"] == segment]
        actions  = get_retention_actions(segment)
        n_cust   = len(seg_df)
        rev_risk = n_cust * avg_monthly * avg_lifetime
        ret_rate = float(actions["expected_retention_rate"].replace("%", "")) / 100
        cost_per = float(actions["estimated_cost_per_customer"].replace("$", ""))
        total_cost = n_cust * cost_per
        rev_saved  = rev_risk * ret_rate
        roi        = ((rev_saved - total_cost) / total_cost * 100) if total_cost > 0 else 0

        summary.append({
            "Segment":            segment,
            "Customers":          n_cust,
            "Revenue at Risk ($)": f"{rev_risk:,.0f}",
            "Retention Rate":     actions["expected_retention_rate"],
            "Programme Cost ($)": f"{total_cost:,.0f}",
            "Revenue Saved ($)":  f"{rev_saved:,.0f}",
            "ROI (%)":            f"{roi:.0f}%"
        })

    return pd.DataFrame(summary)


def print_strategy_report(df_scored):
    """Print the full retention strategy report to console."""
    print("\n" + "=" * 65)
    print("        CUSTOMER RETENTION STRATEGY — EXECUTIVE SUMMARY")
    print("=" * 65)

    for segment in ["High Risk", "Medium Risk", "Low Risk"]:
        seg = df_scored[df_scored["RiskSegment"] == segment]
        actions = get_retention_actions(segment)
        print(f"\n{actions['priority']} — {segment.upper()} ({len(seg)} customers)")
        print(f"  Avg Churn Probability: {seg['ChurnProbability'].mean():.1%}")
        print(f"  Avg Monthly Charges:   ${seg['MonthlyCharges'].mean():.2f}")
        print(f"  Recommended Actions:")
        for a in actions["actions"]:
            print(f"    • {a}")

    print("\n" + "=" * 65)
    print("  ROI ANALYSIS")
    print("=" * 65)
    roi_df = calculate_roi(df_scored)
    print(roi_df.to_string(index=False))
    print("=" * 65)


if __name__ == "__main__":
    print("Strategy module — run via main notebook or model.py")
