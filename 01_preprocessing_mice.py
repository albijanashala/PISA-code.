"""
01_preprocessing_mice.py
"""

import pyreadstat
import pandas as pd
import numpy as np
from miceforest import ImputationKernel
import os

# ========================= CONFIG =========================
OUTPUT_DIR = r"C:\Users\User\Desktop\PISA-code"

# Create folder if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f" Output folder: {OUTPUT_DIR}")

print("\nLoading dataset...")

# List of columns to extract from the PISA dataset
columns = [
    'CNT', 'OECD', 'PV1MATH','PV2MATH','PV3MATH','PV4MATH','PV5MATH',
    'PV6MATH','PV7MATH','PV8MATH','PV9MATH','PV10MATH',
    'PV1SCIE','PV2SCIE','PV3SCIE','PV4SCIE','PV5SCIE',
    'PV6SCIE','PV7SCIE','PV8SCIE','PV9SCIE','PV10SCIE',
    'AGE', 'ST004D01T', 'GRADE', 'IMMIG', 'REPEAT', 
    'DURECEC', 'EXPECEDU', 'WORKHOME', 'STUDYHMW', 
    'WORKPAY', 'EXERPRAC', 'MATHPREF', 'MATHEASE', 
    'MATHMOT', 'MATHPERS', 'MATHEF21', 'EFFORT1', 
    'EFFORT2', 'ANXMAT', 'FAMSUP', 'ESCS', 'HOMEPOS', 
    'MISCED', 'FISCED', 'HISCED', 'PAREDINT', 'HISEI', 
    'BMMJ1', 'BFMJ2', 'COGACRCO', 'COGACMCO', 'DISCLIM',
    'EXPOFA', 'EXPO21ST', 'BULLIED', 'BELONG', 'TARDYSD', 'SKIPPING'
]

df, meta = pyreadstat.read_sav(
    "C:/Users/User/Downloads/STU_QQQ_SPSS/CY08MSP_STU_QQQ.SAV",
    usecols=columns
)

print(f" Dataset loaded: {df.shape[0]:,} students")

# ============================================
# Feature Engineering
# ============================================
# Calculate average scores across Plausible Values (PV)
df['AVGMATH'] = df[[f'PV{i}MATH' for i in range(1,11)]].mean(axis=1)
df['AVGSCIE'] = df[[f'PV{i}SCIE' for i in range(1,11)]].mean(axis=1)
df['STEM_SCORE'] = (df['AVGMATH'] + df['AVGSCIE']) / 2

# Remove individual PV columns to reduce dimensionality
pv_cols = [c for c in df.columns if c.startswith('PV')]
df = df.drop(columns=pv_cols)

# Define variables for the analysis
analysis_vars = [c for c in df.columns if c not in ['CNT', 'OECD', 'AVGMATH', 'AVGSCIE', 'STEM_SCORE']]

# Remove countries where an entire variable is missing
countries_to_remove = []
for country in df['CNT'].unique():
    df_country = df[df['CNT'] == country]
    for var in analysis_vars:
        if len(df_country) > 0 and df_country[var].isnull().all():
            countries_to_remove.append(country)
            break

df = df[~df['CNT'].isin(countries_to_remove)]

# Keep only students who have at least 50% of the data populated
df = df[df[analysis_vars].isnull().sum(axis=1) / len(analysis_vars) <= 0.5].reset_index(drop=True)

# Split by OECD status
df_oecd = df[df['OECD'] == 1.0].reset_index(drop=True)
df_nonoecd = df[df['OECD'] == 0.0].reset_index(drop=True)

print(f"OECD: {df_oecd.shape[0]:,} | non-OECD: {df_nonoecd.shape[0]:,}")

# ============================================
# Saving Checkpoints
# ============================================
files_to_save = {
    "oecd_before_mice.csv": df_oecd,
    "nonoecd_before_mice.csv": df_nonoecd
}

for filename, data in files_to_save.items():
    full_path = os.path.join(OUTPUT_DIR, filename)
    data.to_csv(full_path, index=False)
    print(f" Saved: {filename}")

# ============================================
# MICE Imputation Process
# ============================================
mice_cols = analysis_vars.copy()

for name, group_df in [("oecd", df_oecd), ("nonoecd", df_nonoecd)]:
    print(f"\n🔄 Running MICE for {name.upper()}...")
    kernel = ImputationKernel(group_df[mice_cols].copy(), save_all_iterations_data=False, random_state=42)
    kernel.mice(3) # Running 3 iterations
    
    imputed = kernel.complete_data()
    
    # Re-attach non-imputed columns
    imputed['CNT'] = group_df['CNT'].values
    imputed['OECD'] = group_df['OECD'].values
    imputed['AVGMATH'] = group_df['AVGMATH'].values
    imputed['AVGSCIE'] = group_df['AVGSCIE'].values
    imputed['STEM_SCORE'] = group_df['STEM_SCORE'].values
    
    full_path = os.path.join(OUTPUT_DIR, f"{name}_after_mice.csv")
    imputed.to_csv(full_path, index=False)
    print(f" Saved: {name}_after_mice.csv")

# ============================================
# Combine and Save Final Dataset
# ============================================
df_final = pd.concat([pd.read_csv(os.path.join(OUTPUT_DIR, "oecd_after_mice.csv")),
                      pd.read_csv(os.path.join(OUTPUT_DIR, "nonoecd_after_mice.csv"))], 
                      ignore_index=True)

df_final.to_csv(os.path.join(OUTPUT_DIR, "pisa2022_final.csv"), index=False)

print(f"\n FINAL SAVED: pisa2022_final.csv")
print(f"Total students: {df_final.shape[0]:,}")