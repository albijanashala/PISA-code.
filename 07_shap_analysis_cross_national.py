"""
07_shap_analysis_cross_national.py
==================================
Performs XAI (Explainable AI) using SHAP values on the LightGBM model.
Analyzes feature importance across Global, OECD, and non-OECD groups.
Generates bar plots, beeswarm plots, and a comparison summary.
"""

import pandas as pd
import numpy as np
import shap
import os
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg') # Necessary for saving plots without a popup window
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = r"C:\Users\User\Desktop\PISA-code"

print("Loading dataset...")
input_path = os.path.join(BASE_PATH, "pisa2022_fe.csv")
df = pd.read_csv(input_path)

# Define feature columns
feature_cols = [c for c in df.columns
                if c not in ['CNT', 'OECD',
                             'AVGMATH', 'AVGSCIE',
                             'STEM_SCORE', 'STEM_TARGET']]

# ============================================
# SHAP ANALYSIS FUNCTION
# ============================================
def run_shap(df_group, group_name, color):
    print(f"\n{'='*55}")
    print(f"SHAP Analysis -- {group_name}")

    X = df_group[feature_cols]
    y = df_group['STEM_TARGET']

    # Normalization
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=feature_cols
    )

    X_train, X_test, y_train, _ = train_test_split(
        X_scaled, y, test_size=0.2,
        random_state=42, stratify=y
    )

    # Train LightGBM (The best performing model identified in script 05)
    lgbm = LGBMClassifier(
        learning_rate=0.1, max_depth=7,
        n_estimators=200, verbosity=-1,
        random_state=42
    )
    lgbm.fit(X_train, y_train)
    print(f"Model training complete for {group_name}")

    # Calculate SHAP values — using 5000 samples for computational efficiency
    X_shap = X_test.sample(n=min(5000, len(X_test)), random_state=42)
    explainer   = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(X_shap)

    # Handle binary classification output format differences in SHAP versions
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    print(f"SHAP values calculated successfully.")

    # 1. SHAP Bar Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_shap, plot_type="bar",
                      show=False, max_display=15)
    plt.title(f"SHAP Feature Importance -- {group_name}",
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    bar_plot_path = os.path.join(BASE_PATH, f"shap_bar_{group_name.lower().replace('-','').replace(' ','_')}.png")
    plt.savefig(bar_plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    # 2. SHAP Beeswarm Plot
    plt.figure(figsize=(10, 10))
    shap.summary_plot(sv, X_shap, show=False, max_display=15)
    plt.title(f"SHAP Beeswarm -- {group_name}",
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    beeswarm_plot_path = os.path.join(BASE_PATH, f"shap_beeswarm_{group_name.lower().replace('-','').replace(' ','_')}.png")
    plt.savefig(beeswarm_plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Calculate Mean Absolute SHAP for ranking
    mean_shap = np.abs(sv).mean(axis=0)
    shap_df   = pd.DataFrame({
        'Variable':  feature_cols,
        'SHAP_mean': mean_shap
    }).sort_values('SHAP_mean', ascending=False).reset_index(drop=True)
    shap_df.index += 1

    print(f"\nTop 15 Predictors for {group_name}:")
    print(shap_df.head(15).to_string())

    # Export ranking
    csv_path = os.path.join(BASE_PATH, f"shap_{group_name.lower().replace('-','').replace(' ','_')}.csv")
    shap_df.to_csv(csv_path)

    return shap_df

# ============================================
# EXECUTE ANALYSES
# ============================================

# 1. GLOBAL Analysis
shap_global = run_shap(df, "Global", "#2E5EAA")

# 2. OECD Analysis
df_oecd   = df[df['OECD'] == 1.0].reset_index(drop=True)
shap_oecd = run_shap(df_oecd, "OECD", "#059669")

# 3. NON-OECD Analysis
df_nonoecd   = df[df['OECD'] == 0.0].reset_index(drop=True)
shap_nonoecd = run_shap(df_nonoecd, "non-OECD", "#D97706")

# ============================================
# CROSS-NATIONAL COMPARISON SUMMARY
# ============================================
print(f"\n{'='*70}")
print(f"SHAP COMPARISON SUMMARY: Global vs OECD vs non-OECD")
print(f"{'='*70}")
print(f"{'Rank':<10} {'Global':<20} {'OECD':<20} {'non-OECD':<20}")
print(f"{'-'*70}")

for i in range(15):
    g = shap_global.iloc[i]['Variable']  if i < len(shap_global)  else "---"
    o = shap_oecd.iloc[i]['Variable']    if i < len(shap_oecd)    else "---"
    j = shap_nonoecd.iloc[i]['Variable'] if i < len(shap_nonoecd) else "---"
    print(f"{i+1:<10} {g:<20} {o:<20} {j:<20}")

# Logic to identify Universal vs Context-Specific Predictors
top10_g = set(shap_global.head(10)['Variable'])
top10_o = set(shap_oecd.head(10)['Variable'])
top10_j = set(shap_nonoecd.head(10)['Variable'])

universal     = top10_g & top10_o & top10_j
only_oecd     = top10_o - top10_g - top10_j
only_nonoecd  = top10_j - top10_g - top10_o

print(f"\nUniversal Predictors (Top 10 in all groups): {universal}")
print(f"Specific to OECD: {only_oecd}")
print(f"Specific to non-OECD: {only_nonoecd}")

# Save Final Comparison Table
summary_path = os.path.join(BASE_PATH, "shap_comparison_summary.csv")
comparison_df = pd.DataFrame({
    'Rank': range(1, 16),
    'Global':   shap_global.head(15)['Variable'].values,
    'OECD':     shap_oecd.head(15)['Variable'].values,
    'non_OECD': shap_nonoecd.head(15)['Variable'].values,
})
comparison_df.to_csv(summary_path, index=False)

print(f"\nSHAP Analysis files saved successfully in: {BASE_PATH}")
print(f"Process complete.")