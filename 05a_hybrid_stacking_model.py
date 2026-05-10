"""
05a_hybrid_stacking_model.py
============================
Implements a Hybrid Stacking Classifier using LightGBM, XGBoost, and 
Logistic Regression as base learners, with a Logistic Regression meta-model.
Compares the stacking performance against individual winning models.
"""

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings

warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = r"C:\Users\User\Desktop\PISA-code"

print("Loading datasets...")
train_path = os.path.join(BASE_PATH, "train_data.csv")
test_path = os.path.join(BASE_PATH, "test_data.csv")

train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

# Define features by excluding target and identifiers
feature_cols = [c for c in train.columns
                if c not in ['STEM_TARGET', 'CNT', 'OECD']]

X_train = train[feature_cols]
y_train = train['STEM_TARGET']
X_test  = test[feature_cols]
y_test  = test['STEM_TARGET']

print(f"Train set: {X_train.shape[0]:,} students")
print(f"Test set:  {X_test.shape[0]:,} students")

# ============================================
# HYBRID — Stacking
# ============================================
print(f"\nBuilding Hybrid Stacking model...")
print("(This process may take 15-20 minutes depending on hardware...)")

# Level 1 — Base models with optimized hyperparameters
base_models = [
    ('lgbm', LGBMClassifier(
        learning_rate=0.1, max_depth=7,
        n_estimators=200, random_state=42, verbosity=-1)),
    ('xgb', XGBClassifier(
        learning_rate=0.1, max_depth=5,
        n_estimators=200, subsample=0.8,
        random_state=42, eval_metric='logloss', verbosity=0)),
    ('lr', LogisticRegression(
        C=0.1, penalty='l2',
        random_state=42, max_iter=1000)),
]

# Level 2 — Meta model to aggregate base model predictions
meta_model = LogisticRegression(
    random_state=42, max_iter=1000
)

# Initialize Stacking Classifier
stacking = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1,
    passthrough=False
)

print("Training Stacking Classifier...")
stacking.fit(X_train, y_train)

# Predictions
y_pred  = stacking.predict(X_test)
y_proba = stacking.predict_proba(X_test)[:, 1]

# Evaluation Metrics
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_proba)

print(f"\nHYBRID STACKING RESULTS:")
print(f"{'='*55}")
print(f"Accuracy:  {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall:    {rec:.3f}")
print(f"F1 Score:  {f1:.3f}")
print(f"AUC ROC:   {auc:.3f}")

# ============================================
# COMPARISON WITH PREVIOUS BEST MODELS
# ============================================
print(f"\nModel Comparison Summary:")
print(f"{'Model':<25} {'Acc':>8} {'AUC':>8}")
print(f"{'-'*45}")
# These benchmarks are based on previous script results
print(f"{'LightGBM (Baseline)':<25} {'0.790':>8} {'0.875':>8}")
print(f"{'XGBoost':<25} {'0.789':>8} {'0.873':>8}")
print(f"{'Ensemble (Voting)':<25} {'0.787':>8} {'0.871':>8}")
print(f"{'Hybrid (Stacking)':<25} {acc:>8.3f} {auc:>8.3f}")

# Conclusion Log
if acc > 0.790:
    print(f"\nConclusion: Hybrid Stacking outperformed LightGBM by {acc-0.790:.3f}")
elif acc == 0.790:
    print(f"\nConclusion: Hybrid Stacking performance is identical to LightGBM.")
else:
    print(f"\nConclusion: LightGBM remains the top performer ({0.790-acc:.3f} lead).")

print(f"\nStacking analysis completed.")