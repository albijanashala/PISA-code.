"""
04_feature_selection.py
========================
Performs feature selection using Mutual Information and RFECV (with XGBoost).
Identifies the most predictive variables for the STEM_TARGET.

Input:  pisa2022_final.csv
Output: mi_scores.csv, rfecv_vars.csv
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, RFECV
from xgboost import XGBClassifier
import os

# ========================= CONFIG =========================
BASE_PATH = r"C:\Users\User\Desktop\PISA-code"

print("Loading dataset...")
input_path = os.path.join(BASE_PATH, "pisa2022_final.csv")
df = pd.read_csv(input_path)
print(f"Dataset loaded: {df.shape[0]:,} students, {df.shape[1]} variables")

# ============================================
# STEP 1: Create Target Variable
# ============================================
global_mean = df['STEM_SCORE'].mean()
df['STEM_TARGET'] = (df['STEM_SCORE'] >= global_mean).astype(int)

print(f"\nTarget Variable Summary:")
print(f"   Global Mean STEM_SCORE : {global_mean:.2f}")
print(f"   Class 1 (Competent)    : {df['STEM_TARGET'].sum():,} ({df['STEM_TARGET'].mean()*100:.1f}%)")
print(f"   Class 0 (Not Competent): {(1-df['STEM_TARGET']).sum():,} ({(1-df['STEM_TARGET']).mean()*100:.1f}%)")

# ============================================
# STEP 2: Prepare Features and Target
# ============================================
# Exclude identifiers and redundant score columns
feature_cols = [c for c in df.columns 
                if c not in ['CNT', 'OECD', 'AVGMATH', 'AVGSCIE', 
                            'STEM_SCORE', 'STEM_TARGET']]

X = df[feature_cols]
y = df['STEM_TARGET']

print(f"\nInitial feature count: {len(feature_cols)}")

# ============================================
# STEP 3: Mutual Information Feature Selection
# ============================================
print(f"\nCalculating Mutual Information scores...")

# Mutual information captures any kind of statistical dependency
mi_scores = mutual_info_classif(X, y, random_state=42, n_jobs=-1)

mi_df = pd.DataFrame({
    'Variable': feature_cols,
    'MI_Score': mi_scores
}).sort_values('MI_Score', ascending=False)

print(f"\nTop 20 Variables by Mutual Information:")
print(mi_df.head(20).to_string(index=False))

# ============================================
# STEP 4: RFECV with XGBoost
# ============================================
print(f"\nRunning Recursive Feature Elimination with Cross-Validation (RFECV)...")
print("Note: Processing a 10% sample for computational efficiency.")

# Use a stratified 10% sample to speed up the recursive process
df_sample = df.sample(frac=0.1, random_state=42)
X_sample = df_sample[feature_cols]
y_sample = df_sample['STEM_TARGET']

xgb = XGBClassifier(
    n_estimators=100,
    random_state=42,
    eval_metric='logloss',
    verbosity=0,
    n_jobs=-1
)

# RFECV automatically selects the optimal number of features
rfecv = RFECV(
    estimator=xgb,
    step=1,
    cv=5,
    scoring='accuracy',
    min_features_to_select=5,
    n_jobs=-1
)

rfecv.fit(X_sample, y_sample)

rfecv_vars = [feature_cols[i] for i in range(len(feature_cols)) if rfecv.support_[i]]

print(f"\nRFECV selection complete. {len(rfecv_vars)} variables selected.")

# ============================================
# STEP 5: Comparison of Selection Methods
# ============================================
print(f"\nComparison: Mutual Information vs. RFECV")

mi_top = list(mi_df.head(len(rfecv_vars))['Variable'])

common_vars    = set(mi_top) & set(rfecv_vars)
mi_only        = set(mi_top) - set(rfecv_vars)
rfecv_only     = set(rfecv_vars) - set(mi_top)

print(f"   Common variables     : {len(common_vars)}")
print(f"   Unique to MI         : {len(mi_only)}")
print(f"   Unique to RFECV      : {len(rfecv_only)}")

# ============================================
# STEP 6: Save Results
# ============================================
mi_path = os.path.join(BASE_PATH, "mi_scores.csv")
rfecv_path = os.path.join(BASE_PATH, "rfecv_vars.csv")

mi_df.to_csv(mi_path, index=False)
pd.DataFrame({'RFECV_Selected': rfecv_vars}).to_csv(rfecv_path, index=False)

print(f"\nSelection results saved to:")
print(f"   -> {mi_path}")
print(f"   -> {rfecv_path}")
print(f"\nFeature selection process completed.")