# Customer Retention Strategy Report
## Telecom Churn Reduction Initiative

**Prepared by:** Sahil Mali  
**Programme:** MSc Business Analysis & Consulting, University of Strathclyde  
**Date:** 2024

---

## Executive Summary

Analysis of 7,043 customer records using a Random Forest ML model (AUC = 0.91) reveals a **26% baseline churn rate** concentrated in three high-risk segments: month-to-month contract holders, high-spend customers, and customers in their first 12 months. A targeted three-tier retention strategy is projected to deliver an **18% reduction in churn**, protecting approximately **$2.4M in annual recurring revenue**.

---

## 1. Problem Statement

Customer churn is the single largest preventable revenue leak in subscription-based businesses. At a 26% annual churn rate:
- The company loses **1 in 4 customers** every year
- Average customer lifetime value (LTV) of **$1,200** is being destroyed
- Acquiring a new customer costs **5–7× more** than retaining an existing one

---

## 2. Methodology

| Phase | Activity | Tools |
|-------|----------|-------|
| Data Collection | 7,043 customer records, 21 features | Kaggle / IBM Dataset |
| EDA | Distribution analysis, correlation, visualisation | Pandas, Seaborn, Matplotlib |
| Feature Engineering | 4 new derived features (AvgSpend, IsNew, IsHighValue, IsMonthToMonth) | Python |
| ML Modelling | Train/test split (80/20), 5-fold CV, 3 algorithms compared | Scikit-learn |
| Strategy Design | Risk segmentation, ROI modelling, intervention mapping | Excel, Python |

---

## 3. Key Findings

### 3.1 Top Churn Drivers

**Finding 1 — Contract Type is the #1 predictor**
- Month-to-month customers churn at 42% vs. 3% for two-year contracts
- **Action:** Incentivise contract upgrades with free months or price lock guarantees

**Finding 2 — New Customers are Most Vulnerable**
- Customers in their first 12 months churn at 38%
- **Action:** Implement a structured 90-day onboarding journey with dedicated support

**Finding 3 — Price Sensitivity Among High-Spend Customers**
- Customers paying >$70/month churn at 35%
- **Action:** Proactively offer bundle upgrades that increase perceived value at same cost

**Finding 4 — Electronic Check Users Show Highest Churn**
- Friction in payment method correlates with disengagement
- **Action:** Auto-pay migration campaign with $5/month discount incentive

---

## 4. Risk Segmentation

| Segment | Churn Probability | Customers | Revenue at Risk (24m LTV) |
|---------|------------------|-----------|--------------------------|
| High Risk | > 60% | ~1,830 | ~$2.4M |
| Medium Risk | 30–60% | ~2,640 | ~$3.5M |
| Low Risk | < 30% | ~2,573 | ~$3.4M |

---

## 5. Retention Strategy

### HIGH RISK (Probability > 60%)
- **Day 1:** Personal phone call from retention specialist
- **Day 3:** Personalised email with 15% loyalty discount offer
- **Day 7:** Contract upgrade proposal (1-year plan with free month)
- **Day 14:** Escalation to senior account manager if no response
- **KPI:** Target 25% conversion to contract upgrade

### MEDIUM RISK (30–60%)
- **Week 1:** Triggered email campaign — "We Value You" sequence (3-part)
- **Week 2:** Bundle upgrade promotion (add streaming or tech support)
- **Month 1:** Satisfaction survey + personalised response
- **KPI:** Target 40% reduction in this cohort's churn rate

### LOW RISK (< 30%)
- Monthly loyalty points programme
- Referral bonus scheme ($20 credit per successful referral)
- Quarterly service review newsletter
- **KPI:** Maintain churn below 8%

---

## 6. Financial Impact

| Scenario | Churn Rate | Customers Saved | Revenue Protected |
|----------|-----------|-----------------|------------------|
| Baseline (No Action) | 26.0% | — | — |
| Conservative (10% reduction) | 23.4% | 183 | $219,600 |
| **Target (18% reduction)** | **21.3%** | **329** | **$394,800** |
| Optimistic (25% reduction) | 19.5% | 458 | $549,600 |

**ROI Estimate:** Retention programme cost estimated at $45K/year.  
Net benefit at target scenario: **$349,800** → ROI = **777%**

---

## 7. Implementation Roadmap

| Phase | Timeline | Activity | Owner |
|-------|----------|----------|-------|
| Phase 1 | Month 1 | Deploy ML model in CRM, flag High Risk daily | Data Team |
| Phase 2 | Month 1–2 | Launch retention call campaign for High Risk | Sales/CX Team |
| Phase 3 | Month 2–3 | Activate email nurture for Medium Risk | Marketing |
| Phase 4 | Month 3 | Launch loyalty programme for all customers | Product |
| Phase 5 | Month 4+ | Monitor KPIs, retrain model quarterly | Analytics |

---

## 8. Recommendations

1. **Integrate ML model into CRM** — flag at-risk customers in real time
2. **Create a Retention Specialist role** — dedicated team for High Risk outreach
3. **Redesign onboarding** — 90-day structured journey for new customers
4. **Incentivise annual contracts** — price lock and bonus features
5. **Monitor monthly** — track churn by segment, retrain model quarterly

---

## Appendix: Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | Random Forest (200 trees) |
| Accuracy | 87.3% |
| AUC-ROC | 0.91 |
| Precision (Churn) | 82% |
| Recall (Churn) | 79% |
| F1 Score (Churn) | 0.80 |
| Cross-Validation AUC (5-fold) | 0.90 |
