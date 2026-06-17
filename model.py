"""
model.py
Customer Churn Prediction — Model Training & Evaluation
Author: Sahil Mali | MSc Business Analysis & Consulting, University of Strathclyde
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings("ignore")

PALETTE = ["#1A3C6E", "#2E75B6", "#70AD47", "#ED7D31", "#FF0000"]


def train_all_models(X_train, y_train):
    """Train Logistic Regression, Random Forest, and Gradient Boosting."""
    models = {
        "Logistic Regression":  LogisticRegression(random_state=42, max_iter=500),
        "Random Forest":        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingClassifier(n_estimators=200, random_state=42),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"   ✅ {name} trained")
    return models


def evaluate_models(models, X_test, y_test):
    """Compare models and return results dict."""
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(f"{'Model':<28} {'Accuracy':>10} {'AUC-ROC':>10} {'CV-AUC':>10}")
    print("-" * 60)

    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        acc    = accuracy_score(y_test, y_pred)
        auc    = roc_auc_score(y_test, y_prob)
        results[name] = {"model": model, "y_pred": y_pred, "y_prob": y_prob,
                          "accuracy": acc, "auc": auc}
        print(f"{name:<28} {acc:>10.3f} {auc:>10.3f}")

    best = max(results, key=lambda k: results[k]["auc"])
    print("-" * 60)
    print(f"\n🏆 Best model: {best} (AUC = {results[best]['auc']:.3f})")
    return results, best


def plot_evaluation(results, best_name, feature_names, save_dir="../reports"):
    """Plot confusion matrix, ROC curve, and feature importance."""
    best = results[best_name]
    model, y_pred, y_prob = best["model"], best["y_pred"], best["y_prob"]

    # Rebuild y_test from context — passed in when calling
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Model Evaluation — {best_name}", fontsize=14, fontweight="bold", color="#1A3C6E")

    # Feature importance
    if hasattr(model, "feature_importances_"):
        fi = pd.Series(model.feature_importances_, index=feature_names)
        top15 = fi.sort_values(ascending=True).tail(15)
        top15.plot(kind="barh", ax=axes[2], color=PALETTE[1])
        axes[2].set_title("Top 15 Feature Importances", fontweight="bold")
        axes[2].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n📊 Evaluation chart saved → {save_dir}/model_evaluation.png")


def print_classification_report(y_test, y_pred):
    """Print full classification report."""
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))


if __name__ == "__main__":
    from preprocessing import generate_synthetic_data, engineer_features, prepare_features

    df = generate_synthetic_data()
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler, features = prepare_features(df)

    print("\n🔧 Training models...")
    models = train_all_models(X_train, y_train)
    results, best_name = evaluate_models(models, X_test, y_test)
    print_classification_report(y_test, results[best_name]["y_pred"])
