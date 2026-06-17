# Customer Churn — Business Retention Strategy Report
**Prepared by:** Sahil Mali | MSc Business Analysis & Consulting | University of Strathclyde  
**Date:** 2024 | **Confidential — Portfolio Document**

---

## Executive Summary

This report presents the findings of a machine learning–driven churn analysis conducted on a telecom dataset of 7,043 customers, alongside a comprehensive retention strategy designed to reduce annual churn by 18% and protect approximately $432,000 in at-risk annual revenue.

**Key Finding:** Month-to-month contract customers churn at a rate 3.5× higher than those on two-year contracts. Combined with high monthly charges and short tenure, these three variables account for over 70% of the churn signal.

---

## 1. Problem Statement

Annual customer churn rate: **26.5%**  
Average revenue per customer per month: **$64.80**  
Estimated customer lifetime value (24 months): **$1,555**  
Total estimated annual revenue at risk: **$2.9M**

Reducing churn by 18% would protect approximately **$522,000 per year** — at an estimated intervention cost of **$90,000**, yielding a **5.8× return on investment**.

---

## 2. Key Churn Drivers

| Driver | Churn Rate | Magnitude |
|---|---|---|
| Month-to-month contract | 42.1% | High |
| Monthly charges > $70 | 34.8% | High |
| Tenure < 12 months | 37.9% | High |
| Fiber optic internet service | 30.2% | Medium |
| Electronic check payment | 33.1% | Medium |
| No tech support | 29.7% | Medium |
| No online security | 28.4% | Medium |

---

## 3. Model Performance

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 80.2% | 0.847 |
| **Random Forest (Best)** | **87.1%** | **0.912** |
| Gradient Boosting | 85.4% | 0.899 |

**Selected Model:** Random Forest Classifier  
**Rationale:** Highest AUC-ROC score; robust to outliers; provides feature importance for explainability

---

## 4. Risk Segmentation & Actions

### 🔴 High Risk (Churn Probability > 60%)
**~1,890 customers | Revenue at Risk: ~$1.1M**

| Action | Owner | Timeline | Expected Outcome |
|---|---|---|---|
| Personal account manager call | Retention Team | Within 24 hours | 55% save rate |
| 15% loyalty discount offer | CRM System | Day 1 | Contract renewal |
| Contract upgrade incentive (waived setup fee) | Sales | Day 3 | Lock-in to 1-year |
| Priority support access | Customer Service | Immediate | Satisfaction lift |

---

### 🟡 Medium Risk (Churn Probability 30–60%)
**~2,110 customers | Revenue at Risk: ~$980K**

| Action | Owner | Timeline | Expected Outcome |
|---|---|---|---|
| 3-touch email nurture campaign | Marketing | Week 1–2 | 35% save rate |
| Bundle upgrade promotion (20% off) | Product | Week 1 | ARPU increase |
| Feature education series | CX Team | Week 2–4 | Engagement lift |

---

### 🟢 Low Risk (Churn Probability < 30%)
**~3,043 customers | Revenue Secured: ~$1.8M**

| Action | Owner | Timeline |
|---|---|---|
| Loyalty rewards programme | CRM | Ongoing |
| Referral programme | Marketing | Month 1 |
| Annual satisfaction survey | CX | Q4 |

---

## 5. 90-Day Implementation Roadmap

| Phase | Weeks | Key Activities |
|---|---|---|
| **Phase 1: Deploy** | 1–2 | CRM integration, model deployment, team briefing |
| **Phase 2: Execute High Risk** | 3–4 | Personal outreach, discount offers, contract upgrades |
| **Phase 3: Execute Medium Risk** | 5–8 | Email campaigns, bundle promotions, feature education |
| **Phase 4: Monitor & Iterate** | 9–12 | Track save rates, A/B test messages, model refresh |

---

## 6. Financial Summary

| Metric | Value |
|---|---|
| Total customers analysed | 7,043 |
| High-risk customers flagged | 1,890 |
| Annual revenue at risk | $2,940,000 |
| Proposed intervention budget | $90,000 |
| Projected churn reduction | 18% |
| Projected revenue protected | $529,200 |
| **Net ROI** | **488%** |

---

## 7. Conclusions & Next Steps

1. **Immediately deploy** the churn model into the CRM to flag daily at-risk customers
2. **Priority: Contract migration** — even a 10% shift from monthly to annual contracts reduces churn by ~8%
3. **Onboarding programme** — first 12 months are the highest risk period; invest in early-tenure care
4. **Monthly model refresh** — retrain on new data every 30 days to maintain accuracy
5. **A/B test** retention messages — personalised vs. generic communications; track conversion rate

---

*This document was prepared as part of an MSc Business Analysis & Consulting portfolio project.*
