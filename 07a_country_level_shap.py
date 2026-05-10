"""
07a_country_level_shap.py
==========================
Calculates the mean |SHAP| importance for every variable by country.
Used to correlate individual predictor importance with macro variables.
"""

import pandas as pd
import numpy as np
import shap
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = "C:/Users/User/Desktop/PISA-code"

# ============================================
# 1. LOAD DATASET
# ============================================
print("Loading dataset...")
df = pd.read_csv(f"{BASE_PATH}/pisa2022_fe.csv")

feature_cols = [c for c in df.columns
                if c not in ['CNT', 'OECD',
                             'AVGMATH', 'AVGSCIE',
                             'STEM_SCORE', 'STEM_TARGET']]

print(f"Dataset Shape: {df.shape}")
print(f"Features: {len(feature_cols)}")
print(f"Unique Countries: {df['CNT'].nunique()}")

# ============================================
# 2. TRAIN GLOBAL MODEL
# ============================================
X = df[feature_cols]
y = df['STEM_TARGET']
cnt = df['CNT']  # Keep CNT to re-attach after splitting

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

# Split with stratification - preserving CNT for X_test mapping
X_train, X_test, y_train, y_test, cnt_train, cnt_test = train_test_split(
    X_scaled, y, cnt,
    test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Global LightGBM model...")
lgbm = LGBMClassifier(
    learning_rate=0.1, max_depth=7,
    n_estimators=200, verbosity=-1,
    random_state=42
)
lgbm.fit(X_train, y_train)
print("✅ Training complete.")

# ============================================
# 3. CALCULATE SHAP FOR LARGE SAMPLE
# ============================================
N_SAMPLE = min(30000, len(X_test))
print(f"\nSampling {N_SAMPLE} students for SHAP calculation...")

sample_idx = X_test.sample(n=N_SAMPLE, random_state=42).index
X_shap = X_test.loc[sample_idx]
cnt_shap = cnt_test.loc[sample_idx]

print("Calculating SHAP values (this may take a few minutes)...")
explainer = shap.TreeExplainer(lgbm)
shap_values = explainer.shap_values(X_shap)

if isinstance(shap_values, list):
    sv = shap_values[1]
else:
    sv = shap_values

print(f"SHAP matrix shape: {sv.shape}")

# ============================================
# 4. AGGREGATE BY COUNTRY
# ============================================
print("\nAggregating results by country...")

shap_abs_df = pd.DataFrame(np.abs(sv), columns=feature_cols)
shap_abs_df['CNT'] = cnt_shap.values

country_shap = shap_abs_df.groupby('CNT').mean()
country_shap['N_students'] = shap_abs_df.groupby('CNT').size()
country_shap = country_shap.reset_index()

print(f"\nResults shape: {country_shap.shape}")
print(f"Total countries analyzed: {len(country_shap)}")
print(f"\nCountries with the fewest samples in the SHAP sample:")
print(country_shap.nsmallest(5, 'N_students')[['CNT', 'N_students']])

# ============================================
# 5. SAVE RESULTS
# ============================================
output_path = f"{BASE_PATH}/country_level_shap_values.csv"
country_shap.to_csv(output_path, index=False)
print(f"\n✅ File saved: {output_path}")

# ============================================
# 6. QUICK SUMMARY (Original logic restored)
# ============================================
print("\n" + "="*60)
print("TOP 5 VARIABLES - GLOBAL AVERAGE IMPORTANCE")
print("="*60)
mean_importance = country_shap[feature_cols].mean().sort_values(ascending=False)
print(mean_importance.head(5))

print("\n" + "="*60)
print("COUNTRIES WHERE 'HOMEPOS' (SES) IS MOST IMPORTANT")
print("="*60)
print(country_shap.nlargest(5, 'HOMEPOS')[['CNT', 'HOMEPOS']])

print("\n" + "="*60)
print("COUNTRIES WHERE 'COGACRCO' (Teacher Cognitive Activation) IS MOST IMPORTANT")
print("="*60)
if 'COGACRCO' in country_shap.columns:
    print(country_shap.nlargest(5, 'COGACRCO')[['CNT', 'COGACRCO']])

print("\n" + "="*60)
print("COUNTRIES WHERE 'ANXMAT' (Math Anxiety) IS MOST IMPORTANT")
print("="*60)
print(country_shap.nlargest(5, 'ANXMAT')[['CNT', 'ANXMAT']])

print("\n🎉 Country-level SHAP aggregation finished!")