"""
10_resilience_analysis.py
==========================
Academic Resilience Analysis

Goal: Identify factors that allow students from the bottom SES quartile 
to achieve above-average STEM results.
"""

import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = "C:/Users/User/Desktop/PISA-code/"

print("Loading dataset...")
df = pd.read_csv(os.path.join(BASE_PATH, "pisa2022_fe.csv"))

# ============================================
# STEP 1: Identify Resilient Students
# ============================================
# Bottom quartile of HOMEPOS (poorest 25%)
homepos_q25 = df['HOMEPOS'].quantile(0.25)

# Global STEM Mean
stem_mean = df['STEM_SCORE'].mean()

# Resilient = Low HOMEPOS + STEM Competent (>= mean)
df['RESILIENT'] = (
    (df['HOMEPOS'] <= homepos_q25) & 
    (df['STEM_SCORE'] >= stem_mean)
).astype(int)

# Non-Resilient = Low HOMEPOS + STEM Not Competent (< mean)
df['NON_RESILIENT'] = (
    (df['HOMEPOS'] <= homepos_q25) & 
    (df['STEM_SCORE'] < stem_mean)
).astype(int)

n_rez     = df['RESILIENT'].sum()
n_jorez   = df['NON_RESILIENT'].sum()
n_low_ses = (df['HOMEPOS'] <= homepos_q25).sum()

print(f"\nResilience Statistics:")
print(f"   Low SES Threshold (HOMEPOS <= {homepos_q25:.2f}): {n_low_ses:,} students")
print(f"   Resilient (Low SES + Competent):     {n_rez:,} ({n_rez/n_low_ses*100:.1f}%)")
print(f"   Non-Resilient (Low SES + Struggling): {n_jorez:,} ({n_jorez/n_low_ses*100:.1f}%)")

# ============================================
# STEP 2: Feature Comparison (Means)
# ============================================
df_rez   = df[df['RESILIENT'] == 1]
df_jorez = df[df['NON_RESILIENT'] == 1]

vars_interest = [
    'MATHMOT', 'MATHEF21', 'EFFORT1', 'EFFORT2',
    'ANXMAT', 'COGACRCO', 'COGACMCO', 'FAMSUP',
    'STUDYHMW', 'WORKPAY', 'EXERPRAC', 'BELONG',
    'DISCLIM', 'TARDYSD', 'SKIPPING'
]

print(f"\nComparison: Resilient vs Non-Resilient Means:")
print(f"{'Variable':<15} {'Resilient':>12} {'Non-Resilient':>14} {'Difference':>12}")
print("-" * 55)

diffs = []
for v in vars_interest:
    m_rez   = df_rez[v].mean()
    m_jorez = df_jorez[v].mean()
    diff    = m_rez - m_jorez
    diffs.append({'Variable': v, 'Resilient': m_rez, 'Non_Resilient': m_jorez, 'Diff': diff})
    print(f"{v:<15} {m_rez:>12.3f} {m_jorez:>14.3f} {diff:>+12.3f}")

# ============================================
# STEP 3: SHAP for Resilience Prediction
# ============================================
print(f"\nTraining predictive model for Resilience factors...")

# Focus only on the Low-SES subgroup
df_analysis = df[df['HOMEPOS'] <= homepos_q25].copy()
df_analysis['TARGET_RES'] = (df_analysis['STEM_SCORE'] >= stem_mean).astype(int)

feature_cols = [c for c in df.columns
                if c not in ['CNT', 'OECD', 'AVGMATH', 'AVGSCIE',
                             'STEM_SCORE', 'STEM_TARGET',
                             'RESILIENT', 'NON_RESILIENT']]

X = df_analysis[feature_cols]
y = df_analysis['TARGET_RES']

scaler   = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

lgbm = LGBMClassifier(
    learning_rate=0.1, max_depth=7,
    n_estimators=200, verbosity=-1, random_state=42
)
lgbm.fit(X_train, y_train)

acc = accuracy_score(y_test, lgbm.predict(X_test))
print(f"Accuracy (Predicting Resilience among Low-SES): {acc:.3f}")

# SHAP values
X_shap      = X_test.sample(n=min(3000, len(X_test)), random_state=42)
explainer   = shap.TreeExplainer(lgbm)
shap_values = explainer.shap_values(X_shap)
sv = shap_values[1] if isinstance(shap_values, list) else shap_values

mean_shap = np.abs(sv).mean(axis=0)
shap_rez  = pd.DataFrame({
    'Variable': feature_cols,
    'SHAP_Importance': mean_shap
}).sort_values('SHAP_Importance', ascending=False)

print(f"\nTop 10 Predictors of Academic Resilience:")
print(shap_rez.head(10).to_string(index=False))

# ============================================
# STEP 4: Visualization
# ============================================
diffs_df = pd.DataFrame(diffs).sort_values('Diff', ascending=True)

plt.figure(figsize=(10, 7))
colors = ['#DC2626' if x < 0 else '#059669' for x in diffs_df['Diff']]
plt.barh(diffs_df['Variable'], diffs_df['Diff'], color=colors)
plt.axvline(x=0, color='black', linewidth=0.8)
plt.title('Resilient vs Non-Resilient Students\n(Mean Difference of Factors)',
          fontsize=13, fontweight='bold')
plt.xlabel('Difference (Resilient - Non-Resilient)')
plt.tight_layout()
plt.savefig(os.path.join(BASE_PATH, "resilience_comparison.png"), dpi=150)
plt.close()

# Save results
shap_rez.to_csv(os.path.join(BASE_PATH, "shap_resilience_factors.csv"), index=False)

print(f"\nSaved: resilience_comparison.png")
print(f"Saved: shap_resilience_factors.csv")
print("\nResilience Analysis Complete!")