"""
churn_model.py
==============
Reusable ChurnPredictor class — train once, score any customer dataset.
Author: Sahil Mali | MSc Business Analysis & Consulting, Strathclyde
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')


class ChurnPredictor:
    """
    End-to-end churn prediction pipeline.

    Usage
    -----
    model = ChurnPredictor()
    model.fit(X_train, y_train)
    risk_df = model.score_customers(X_all)
    model.print_strategy_report(risk_df)
    """

    def __init__(self, n_estimators=200, max_depth=12, random_state=42):
        self.clf      = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=4,
            random_state=random_state
        )
        self.scaler   = StandardScaler()
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """Train the model on preprocessed features."""
        X_s = self.scaler.fit_transform(X_train)
        self.clf.fit(X_s, y_train)
        self.feature_names_ = list(X_train.columns) if hasattr(X_train, 'columns') else None
        self.is_fitted = True

        # Cross-validation score
        cv_auc = cross_val_score(self.clf, X_s, y_train, cv=5, scoring='roc_auc').mean()
        print(f"✅ Model trained | CV AUC (5-fold): {cv_auc:.4f}")
        return self

    def predict(self, X):
        """Return binary predictions (0=Retained, 1=Churned)."""
        if not self.is_fitted:
            raise ValueError("Call .fit() before .predict()")
        return self.clf.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        """Return churn probability for each customer."""
        if not self.is_fitted:
            raise ValueError("Call .fit() before .predict_proba()")
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]

    def evaluate(self, X_test, y_test):
        """Print full evaluation report."""
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        acc     = accuracy_score(y_test, y_pred)
        auc     = roc_auc_score(y_test, y_proba)

        print(f"\n{'='*50}")
        print(f"  MODEL EVALUATION REPORT")
        print(f"{'='*50}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  AUC-ROC  : {auc:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Retained','Churned'])}")
        return {'accuracy': acc, 'auc': auc}

    def score_customers(self, X_all, monthly_charges=None):
        """
        Score all customers and return risk-segmented DataFrame.

        Returns
        -------
        DataFrame with ChurnProbability and RiskSegment columns
        """
        probs = self.predict_proba(X_all)
        result = pd.DataFrame({'ChurnProbability': probs})
        result['RiskSegment'] = pd.cut(
            probs, bins=[0, 0.30, 0.60, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )
        result['RecommendedAction'] = result['RiskSegment'].map({
            'Low Risk'    : 'Standard loyalty programme',
            'Medium Risk' : 'Automated nurture campaign + bundle offer',
            'High Risk'   : 'Immediate personal outreach + 15% discount',
        })
        if monthly_charges is not None:
            result['MonthlyCharges'] = monthly_charges.values
            result['AnnualRevenueAtRisk'] = result['MonthlyCharges'] * 12 * result['ChurnProbability']
        return result

    def get_feature_importance(self, top_n=15):
        """Return top N most important features."""
        if self.feature_names_ is None:
            return None
        fi = pd.Series(self.clf.feature_importances_, index=self.feature_names_)
        return fi.nlargest(top_n).round(4)

    def print_strategy_report(self, risk_df, avg_monthly=65.0):
        """Print executive-level retention strategy summary."""
        seg_counts  = risk_df['RiskSegment'].value_counts()
        high_risk_n = seg_counts.get('High Risk', 0)
        revenue_risk= high_risk_n * avg_monthly * 24

        print("\n" + "="*60)
        print("       RETENTION STRATEGY — EXECUTIVE SUMMARY")
        print("="*60)
        print("\n📊 Customer Risk Segmentation:")
        for seg in ['High Risk', 'Medium Risk', 'Low Risk']:
            n   = seg_counts.get(seg, 0)
            pct = n / len(risk_df) * 100
            icon = {'High Risk':'🔴','Medium Risk':'🟡','Low Risk':'🟢'}[seg]
            print(f"   {icon} {seg:<14}: {n:>5,} customers ({pct:.1f}%)")
        print(f"\n💰 2-Year Revenue at Risk (High Risk): ${revenue_risk:,.0f}")
        print(f"\n🎯 Actions:")
        print("   🔴 HIGH RISK   → Personal call (24hr) + 15% discount + account manager")
        print("   🟡 MEDIUM RISK → Email nurture + bundle upgrade promotion")
        print("   🟢 LOW RISK    → Loyalty programme + referral activation")
        saved = int(high_risk_n * 0.18)
        print(f"\n✅ Projected Impact (18% reduction):")
        print(f"   Customers saved         : ~{saved:,}")
        print(f"   Annual revenue protected: ~${saved*avg_monthly*12:,.0f}")
        print("="*60)


if __name__ == "__main__":
    # Quick smoke-test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)
    model = ChurnPredictor()
    model.fit(X_train, y_train)
    model.evaluate(X_test, y_test)
    print("\n✅ ChurnPredictor smoke-test passed!")
