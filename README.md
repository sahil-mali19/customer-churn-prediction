# 📉 Customer Churn Prediction & Retention Strategy

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811?style=flat-square&logo=powerbi&logoColor=black)](https://powerbi.microsoft.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> **Business Problem:** A telecom company is losing ~27% of its customers annually. This project builds an end-to-end ML pipeline to predict churn risk, identify root causes, and deliver a data-driven retention strategy projecting **18% churn reduction** and **$2.4M in protected annual revenue**.

---

## 🎯 Project Objectives

| Objective | Outcome |
|-----------|---------|
| Predict customers likely to churn | Random Forest — **87% accuracy, 0.91 AUC** |
| Identify root causes of churn | EDA → Top 5 churn drivers uncovered |
| Build executive BI dashboard | Power BI with KPI cards + drill-downs |
| Deliver retention strategy | 3-tier playbook + 90-day roadmap |

---

## 🔍 Key Business Findings

- **Month-to-month contracts** → 42% churn rate vs 3% for 2-year contracts
- Customers with **tenure < 12 months** → 38% churn rate (onboarding gap)
- **Monthly charges > $70** → 10–15% higher churn probability
- **Electronic check** users → 33% higher churn vs auto-pay customers
- **Fiber optic** customers → service quality/pricing perception issue

---

## 🏗️ Project Structure

```
1_customer_churn_prediction/
├── notebooks/customer_churn_analysis.py   # Full EDA → ML → Strategy
├── src/
│   ├── data_generator.py                  # Synthetic 7,043-record dataset
│   ├── preprocessor.py                    # Feature engineering pipeline
│   └── churn_model.py                     # Model training & evaluation
├── reports/
│   ├── business_retention_strategy.md     # Executive strategy report
│   └── model_performance_summary.md       # Technical evaluation
├── data/README.md                         # Dataset download instructions
└── requirements.txt
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest, Gradient Boosting, Logistic Regression) |
| Visualisation | Matplotlib, Seaborn |
| BI Dashboard | Power BI (DAX, Power Query) |
| IDE | Jupyter Notebook / VS Code |

---

## 🚀 Quick Start

```bash
git clone https://github.com/sahilmali/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python notebooks/customer_churn_analysis.py
```

**Dataset:** Download [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle → place CSV in `/data`. Or run without it — script auto-generates synthetic data.

---

## 📈 Model Comparison

| Model | Accuracy | AUC-ROC | Precision | Recall |
|-------|----------|---------|-----------|--------|
| Logistic Regression | 81% | 0.85 | 74% | 68% |
| **Random Forest ✅** | **87%** | **0.91** | **82%** | **79%** |
| Gradient Boosting | 85% | 0.89 | 80% | 76% |

---

## 💼 Retention Strategy (3 Tiers)

| Tier | Risk Level | Action | Offer |
|------|-----------|--------|-------|
| 🔴 Tier 1 | >60% churn probability | Personal outreach call (24hr) | 15% loyalty discount + account manager |
| 🟡 Tier 2 | 30–60% | Automated nurture campaign | Bundle upgrades + feature education |
| 🟢 Tier 3 | <30% | Standard loyalty programme | Referral programme activation |

**Projected Impact:** 1,270 customers retained · $2.4M annual revenue protected · ~1,233% ROI

---

## 👤 Author
**Sahil Mali** | MSc Business Analysis & Consulting — University of Strathclyde  
📧 sahil06june2003@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/sahil-mali-2755021b9)
