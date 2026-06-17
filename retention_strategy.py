"""
retention_strategy.py
=====================
Translates ML model outputs into actionable business retention strategy.
Author: Sahil Mali | MSc Business Analysis & Consulting, Strathclyde
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

NAVY  = '#1A3C6E'
STEEL = '#2E75B6'
RED   = '#FF3B30'
AMBER = '#FF9500'
GREEN = '#34C759'


def build_retention_strategy(df_raw, model, preprocessor):
    """
    Segment all customers by churn risk and produce retention playbook.

    Args:
        df_raw:         Original (unprocessed) DataFrame
        model:          Fitted sklearn model
        preprocessor:   Fitted ChurnPreprocessor instance
    """
    print("\n" + "═"*60)
    print("  BUSINESS RETENTION STRATEGY")
    print("═"*60)

    # Re-preprocess full dataset for scoring
    df_score = df_raw.copy()
    _, _, _, _, X_full, _ = preprocessor.fit_transform(df_score)
    X_scaled = preprocessor.transform(X_full)

    churn_probs = model.predict_proba(X_scaled)[:, 1]

    # Attach scores to original data
    df_out = df_raw.copy()
    df_out['ChurnProbability'] = churn_probs
    df_out['RiskTier'] = pd.cut(
        df_out['ChurnProbability'],
        bins=[0, 0.30, 0.60, 1.0],
        labels=['🟢 Low Risk', '🟡 Medium Risk', '🔴 High Risk']
    )

    # ── Business metrics ──────────────────────────────────────────────────────
    avg_monthly  = df_out['MonthlyCharges'].mean()
    avg_ltv_mo   = 24   # assumed customer lifecycle months
    seg_counts   = df_out['RiskTier'].value_counts()
    high_risk_n  = seg_counts.get('🔴 High Risk', 0)
    revenue_risk = high_risk_n * avg_monthly * avg_ltv_mo
    saved        = int(high_risk_n * 0.18)
    revenue_save = revenue_risk * 0.18

    print(f"\n📊 Risk Segmentation:")
    for tier, count in seg_counts.items():
        pct = count / len(df_out) * 100
        print(f"   {tier:<18} {count:>5} customers  ({pct:.1f}%)")

    print(f"\n💰 Revenue at Risk (High Risk segment):")
    print(f"   High Risk customers  : {high_risk_n:,}")
    print(f"   Avg Monthly Charge   : ${avg_monthly:.2f}")
    print(f"   Assumed LTV horizon  : {avg_ltv_mo} months")
    print(f"   Total Revenue at Risk: ${revenue_risk:,.0f}")

    print(f"\n✅ Projected Retention Impact (18% reduction model):")
    print(f"   Customers saved      : ~{saved:,}")
    print(f"   Revenue protected    : ~${revenue_save:,.0f}")

    print(f"\n📋 Retention Playbook:")
    print("─"*60)
    playbook = {
        '🔴 High Risk': [
            'Immediate outreach — personal phone call within 24 hours',
            'Offer 15% loyalty discount for 6-month commitment',
            'Assign dedicated account manager',
            'Present contract upgrade incentive (1-year → 2-year)',
        ],
        '🟡 Medium Risk': [
            'Triggered email nurture sequence (3-email campaign)',
            'In-app bundle upgrade promotion (10% off)',
            'Feature education — highlight underused services',
            'Satisfaction survey → flag detractors for escalation',
        ],
        '🟢 Low Risk': [
            'Standard loyalty rewards programme',
            'Referral programme activation ($20 credit)',
            'Upsell opportunity — premium features',
        ]
    }
    for tier, actions in playbook.items():
        print(f"\n  {tier}:")
        for a in actions:
            print(f"    • {a}")

    # ── Visualisation ─────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Customer Risk Segmentation & Retention Strategy',
                 fontsize=13, fontweight='bold', color=NAVY)

    # Donut chart
    colors = [GREEN, AMBER, RED]
    sizes  = [seg_counts.get(t, 0) for t in ['🟢 Low Risk','🟡 Medium Risk','🔴 High Risk']]
    wedges, texts, auto = ax1.pie(sizes, colors=colors, autopct='%1.1f%%',
                                   startangle=90, pctdistance=0.75,
                                   wedgeprops=dict(width=0.5, edgecolor='white'))
    ax1.set_title('Customer Risk Distribution', fontweight='bold')
    ax1.legend(['Low Risk', 'Medium Risk', 'High Risk'],
               loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.1))

    # Revenue impact bar
    categories = ['Revenue\nat Risk', 'Revenue\nProtected\n(18% reduction)']
    values     = [revenue_risk, revenue_save]
    bars = ax2.bar(categories, [v/1e6 for v in values],
                   color=[RED, GREEN], alpha=0.85, edgecolor='white', linewidth=1.5)
    ax2.set_title('Business Impact ($M)', fontweight='bold')
    ax2.set_ylabel('Revenue ($M)')
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'${val/1e6:.2f}M', ha='center', fontweight='bold', fontsize=11)
    ax2.set_ylim(0, max(values)/1e6 * 1.25)

    plt.tight_layout()
    plt.savefig('../reports/retention_strategy.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n📊 Saved: reports/retention_strategy.png")

    df_out.to_csv('../reports/customer_risk_scores.csv', index=False)
    print("📁 Saved: reports/customer_risk_scores.csv")

    return df_out
