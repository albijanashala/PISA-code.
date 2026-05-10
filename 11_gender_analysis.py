"""
11_gender_analysis.py
======================
Gender-Based SHAP Analysis

Goal: Compare feature importance for STEM competence between 
female and male students to identify gender-specific predictors.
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

# Exclude target and administrative columns
feature_cols = [c for c in df.columns
                if c not in ['CNT', 'OECD', 'AVGMATH', 'AVGSCIE',
                             'STEM_SCORE', 'STEM_TARGET',
                             'REZILENT', 'JO_REZILENT']]

# ST004D01T: 1=Female, 2=Male
df_fem  = df[df['ST004D01T'] == 1.0].reset_index(drop=True)
df_male = df[df['ST004D01T'] == 2.0].reset_index(drop=True)

print(f"\nDescriptive Statistics:")
print(f"   Females: {len(df_fem):,} ({len(df_fem)/len(df)*100:.1f}%)")
print(f"   Males:   {len(df_male):,} ({len(df_male)/len(df)*100:.1f}%)")
print(f"\n   STEM Competence (Females): {df_fem['STEM_TARGET'].mean()*100:.1f}%")
print(f"   STEM Competence (Males):   {df_male['STEM_TARGET'].mean()*100:.1f}%")

# ============================================
# SHAP FUNCTION FOR GROUP ANALYSIS
# ============================================
def shap_per_group(df_group, group_name):
    X = df_group[feature_cols]
    y = df_group['STEM_TARGET']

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
    print(f"\nGroup: {group_name} | Accuracy: {acc:.3f}")

    # Use a sample for SHAP calculation to save time
    X_shap      = X_test.sample(n=min(3000, len(X_test)), random_state=42)
    explainer   = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(X_shap)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    mean_shap = np.abs(sv).mean(axis=0)
    shap_df   = pd.DataFrame({
        'Variable': feature_cols,
        'SHAP_mean': mean_shap
    }).sort_values('SHAP_mean', ascending=False).reset_index(drop=True)
    shap_df.index += 1

    print(f"Top 10 Predictors for {group_name}:")
    print(shap_df.head(10).to_string())

    output_csv = os.path.join(BASE_PATH, f"shap_{group_name.lower()}.csv")
    shap_df.to_csv(output_csv)

    # Bar plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_shap, plot_type="bar",
                      show=False, max_display=15)
    plt.title(f"SHAP Feature Importance - {group_name}",
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    output_png = os.path.join(BASE_PATH, f"shap_bar_{group_name.lower()}.png")
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    plt.close()

    return shap_df, acc

# ============================================
# ANALYSIS EXECUTION
# ============================================
print("\nProcessing: Females...")
shap_fem, acc_fem = shap_per_group(df_fem, "Females")

print("\nProcessing: Males...")
shap_male, acc_male = shap_per_group(df_male, "Males")

# ============================================
# COMPARISON SUMMARY
# ============================================
print(f"\n{'='*65}")
print(f"SHAP COMPARISON - Females vs Males")
print(f"{'='*65}")
print(f"{'Rank':<5} {'Females':<25} {'Males':<25} {'Match?'}")
print(f"{'-'*65}")
for i in range(15):
    f = shap_fem.iloc[i]['Variable']  if i < len(shap_fem)  else "---"
    m = shap_male.iloc[i]['Variable'] if i < len(shap_male) else "---"
    match = "YES" if f == m else "NO"
    print(f"{i+1:<5} {f:<25} {m:<25} {match}")

top10_fem  = set(shap_fem.head(10)['Variable'])
top10_male = set(shap_male.head(10)['Variable'])

universal     = top10_fem & top10_male
only_females  = top10_fem  - top10_male
only_males    = top10_male - top10_fem

print(f"\nUniversal Predictors (Both): {universal}")
print(f"Specific to Females:         {only_females}")
print(f"Specific to Males:           {only_males}")

print(f"\nModel Accuracy Summary:")
print(f"   Females: {acc_fem:.3f}")
print(f"   Males:   {acc_male:.3f}")

print(f"\nGender-Based Analysis Complete!")