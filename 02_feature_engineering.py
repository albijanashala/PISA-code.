"""
02_feature_engineering.py
=========================
Creates the STEM_TARGET variable and generates interaction terms.
Saves the engineered dataset as pisa2022_fe.csv.
"""

import pandas as pd
import numpy as np
import os

# ========================= CONFIG =========================
OUTPUT_DIR = r"C:\Users\User\Desktop\PISA-code"

print("Loading dataset...")
input_path = os.path.join(OUTPUT_DIR, "pisa2022_final.csv")
df = pd.read_csv(input_path)
print(f"Dataset loaded: {df.shape[0]:,} students, {df.shape[1]} variables")

# ============================================
# STEP 1: Create Target Variable (STEM_TARGET)
# ============================================
# The target is defined as 1 if the student is at or above the global mean STEM score
global_mean = df['STEM_SCORE'].mean()
df['STEM_TARGET'] = (df['STEM_SCORE'] >= global_mean).astype(int)

print(f"\nSTEM_TARGET variable created")
print(f"   Global Mean STEM_SCORE : {global_mean:.2f}")
print(f"   Class 1 (Competent)    : {df['STEM_TARGET'].sum():,} ({df['STEM_TARGET'].mean()*100:.1f}%)")
print(f"   Class 0 (Not Competent): {(1-df['STEM_TARGET']).sum():,} ({(1-df['STEM_TARGET']).mean()*100:.1f}%)")

# ============================================
# STEP 2: Feature Engineering - Interaction Terms
# ============================================
print(f"\nCreating interaction terms...")

# Interaction terms help capture non-linear relationships between predictors
# Filling NaNs with 0 ensures the multiplication results in 0 if data is missing
df['HOMEPOS_x_MATHMOT']   = df['HOMEPOS'].fillna(0) * df['MATHMOT'].fillna(0)
df['ANXMAT_x_COGACRCO']   = df['ANXMAT'].fillna(0) * df['COGACRCO'].fillna(0)
df['WORKPAY_x_STUDYHMW']  = df['WORKPAY'].fillna(0) * df['STUDYHMW'].fillna(0)
df['GENDER_x_ANXMAT']     = df['ST004D01T'].fillna(0) * df['ANXMAT'].fillna(0)

print("Interaction terms created successfully")

# ============================================
# STEP 3: Statistics of New Variables
# ============================================
new_vars = ['HOMEPOS_x_MATHMOT', 'ANXMAT_x_COGACRCO',
            'WORKPAY_x_STUDYHMW', 'GENDER_x_ANXMAT']

print(f"\nStatistics of interaction terms:")
for var in new_vars:
    print(f"\n{var}:")
    print(f"   Min : {df[var].min():.3f}")
    print(f"   Max : {df[var].max():.3f}")
    print(f"   Mean: {df[var].mean():.3f}")
    print(f"   Std : {df[var].std():.3f}")

# ============================================
# STEP 4: Correlation with Target
# ============================================
print(f"\nCorrelation with STEM_TARGET:")
for var in new_vars:
    corr = df[var].corr(df['STEM_TARGET'])
    print(f"   {var}: {corr:.4f}")

# ============================================
# STEP 5: Save Engineered Dataset
# ============================================
output_path = os.path.join(OUTPUT_DIR, "pisa2022_fe.csv")
df.to_csv(output_path, index=False)

print(f"\nEngineered dataset saved successfully!")
print(f"Location : {output_path}")
print(f"Final shape: {df.shape[0]:,} students, {df.shape[1]} variables")
print(f"\nProcess complete. Ready for modeling.")