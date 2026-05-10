"""
04_train_test_split_scaling.py
==============================
Splits the engineered dataset into training and testing sets (80/20).
Applies StandardScaler normalization and saves the final datasets for modeling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# ========================= CONFIG =========================
BASE_PATH = r"C:\Users\User\Desktop\PISA-code"

print("Loading dataset...")
input_path = os.path.join(BASE_PATH, "pisa2022_fe.csv")
df = pd.read_csv(input_path)
print(f"Loaded: {df.shape[0]:,} students, {df.shape[1]} variables")

# ============================================
# STEP 1: Define Variables
# ============================================
# Select features by excluding identifiers and target variables
feature_cols = [c for c in df.columns
                if c not in ['CNT', 'OECD',
                             'AVGMATH', 'AVGSCIE',
                             'STEM_SCORE', 'STEM_TARGET']]

X = df[feature_cols]
y = df['STEM_TARGET']

print(f"\nFeatures (X): {len(feature_cols)} variables")
print(f"Target   (y): {y.nunique()} classes")
print(f"   Class 1: {y.sum():,} ({y.mean()*100:.1f}%)")
print(f"   Class 0: {(1-y).sum():,} ({(1-y).mean()*100:.1f}%)")

# ============================================
# STEP 2: Train/Test Split 80/20
# ============================================
# Stratify ensures the 0/1 ratio is the same in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTrain/Test Split 80/20:")
print(f"   Train: {X_train.shape[0]:,} students ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Test:  {X_test.shape[0]:,} students ({X_test.shape[0]/len(X)*100:.1f}%)")

# ============================================
# STEP 3: Normalization — StandardScaler
# ============================================
print(f"\nNormalizing data...")

scaler = StandardScaler()

# Fit on training data only to prevent data leakage, then transform both sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Convert arrays back to DataFrames to preserve column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=feature_cols)

print(f"Normalization complete!")

# ============================================
# STEP 4: Save Datasets
# ============================================
# Re-attach target variable
X_train_scaled['STEM_TARGET'] = y_train.values
X_test_scaled['STEM_TARGET']  = y_test.values

# Re-attach CNT and OECD for cross-national analysis and evaluation
X_train_scaled['CNT']  = df.loc[X_train.index, 'CNT'].values
X_test_scaled['CNT']   = df.loc[X_test.index,  'CNT'].values
X_train_scaled['OECD'] = df.loc[X_train.index, 'OECD'].values
X_test_scaled['OECD']  = df.loc[X_test.index,  'OECD'].values

# Define save paths
train_file = os.path.join(BASE_PATH, "train_data.csv")
test_file = os.path.join(BASE_PATH, "test_data.csv")

# Save to CSV
X_train_scaled.to_csv(train_file, index=False)
X_test_scaled.to_csv(test_file, index=False)

print(f"\nFiles saved successfully:")
print(f"   train_data.csv -> {X_train_scaled.shape[0]:,} students")
print(f"   test_data.csv  -> {X_test_scaled.shape[0]:,} students")
print(f"\nReady for Machine Learning Modeling.")