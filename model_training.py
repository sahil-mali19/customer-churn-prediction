"""
model_training.py
─────────────────
ML model training, hyperparameter tuning & evaluation for Churn Prediction.
Author : Sahil Mali | MSc Business Analysis & Consulting | University of Strathclyde
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
import os
import sys
sys.path.append(os.path.dirname(__file__))
from data_preprocessing import load_data, clean_data, engineer_features, encode_features, get_X_y

NAVY  = '#1A3C6E'
STEEL = '#2E75B6'
GREEN = '#70AD47'
RED   = '#FF0000'
PALETTE = [NAVY, STEEL, GREEN, '#ED7D31', RED]


def prepare_splits(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    print(f"✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    return X_train_s, X_test_s, y_train, y_test, scaler


def train_all_models(X_train_s, y_train):
    """Train and return Logistic Regression, Random Forest and Gradient Boosting."""
    models = {
        'Logistic Regression': LogisticRegression(C=1.0, random_state=42, max_iter=500),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                      min_samples_leaf=5, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                           max_depth=4, random_state=42),
    }
    print("\n🔄 Training models...")
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        print(f"   ✅ {name} trained")
    return models


def evaluate_models(models, X_train_s, X_test_s, y_train, y_test):
    """Evaluate all models and return a results dict."""
    results = {}
    print(f"\n{'Model':<28} {'Accuracy':>9} {'AUC-ROC':>8} {'CV-AUC':>8}")
    print('-' * 58)
    for name, model in models.items():
        y_pred  = model.predict(X_test_s)
        y_prob  = model.predict_proba(X_test_s)[:, 1]
        acc     = accuracy_score(y_test, y_pred)
        auc     = roc_auc_score(y_test, y_prob)
        cv_auc  = cross_val_score(model, X_train_s, y_train, cv=5, scoring='roc_auc').mean()
        results[name] = {'model': model, 'accuracy': acc, 'auc': auc, 'cv_auc': cv_auc,
                         'y_pred': y_pred, 'y_prob': y_prob}
        print(f"{name:<28} {acc:>9.3f} {auc:>8.3f} {cv_auc:>8.3f}")
    best_name = max(results, key=lambda k: results[k]['auc'])
    print(f"\n🏆 Best Model: {best_name}  (AUC = {results[best_name]['auc']:.3f})")
    return results, best_name


def plot_evaluation(results, best_name, feature_names, output_dir='../reports'):
    """Generate and save evaluation charts for best model."""
    os.makedirs(output_dir, exist_ok=True)
    r = results[best_name]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Model Evaluation — {best_name}', fontsize=14, fontweight='bold', color=NAVY)

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        r['y_test'], r['y_pred'], ax=axes[0],
        colorbar=False, cmap='Blues', display_labels=['Retained', 'Churned']
    )
    axes[0].set_title('Confusion Matrix', fontweight='bold')

    # ROC Curve — all models
    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(res['y_test'], res['y_prob'])
        ls = '-' if name == best_name else '--'
        axes[1].plot(fpr, tpr, lw=2, linestyle=ls, color=PALETTE[i],
                     label=f"{name} (AUC={res['auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curves — All Models', fontweight='bold')
    axes[1].legend(fontsize=8)

    # Feature Importance
    model = results[best_name]['model']
    if hasattr(model, 'feature_importances_'):
        import pandas as pd
        fi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(15)
        fi.plot(kind='barh', ax=axes[2], color=STEEL)
        axes[2].set_title('Top 15 Feature Importances', fontweight='bold')
        axes[2].set_xlabel('Importance Score')

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'model_evaluation.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Evaluation chart saved → {out_path}")


if __name__ == '__main__':
    import pandas as pd
    df = load_data('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)
    X, y = get_X_y(df)
    X_train_s, X_test_s, y_train, y_test, scaler = prepare_splits(X, y)
    models = train_all_models(X_train_s, y_train)

    # Attach test labels so plot function can access them
    for name in models:
        pass  # evaluation stores predictions inside
    results, best_name = evaluate_models(models, X_train_s, X_test_s, y_train, y_test)
    # Add y_test ref
    for k in results:
        results[k]['y_test'] = y_test

    plot_evaluation(results, best_name, list(X.columns))
    print('\n📋 Classification Report:')
    print(classification_report(y_test, results[best_name]['y_pred'],
                                target_names=['Retained', 'Churned']))
