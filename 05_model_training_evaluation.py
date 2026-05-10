"""
05_model_training_evaluation.py
===============================
Performs hyperparameter tuning and trains multiple ML models.
Evaluates performance using Accuracy, Precision, Recall, F1, and AUC.
Saves the final performance metrics to model_results.csv.
"""

import pandas as pd
import numpy as np
import os
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings

warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = r"C:\Users\User\Desktop\PISA-code"

print("Loading datasets...")
train_path = os.path.join(BASE_PATH, "train_data.csv")
test_path = os.path.join(BASE_PATH, "test_data.csv")

train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

# Define feature columns by excluding targets and identifiers
feature_cols = [c for c in train.columns
                if c not in ['STEM_TARGET', 'CNT', 'OECD']]

X_train = train[feature_cols]
y_train = train['STEM_TARGET']
X_test  = test[feature_cols]
y_test  = test['STEM_TARGET']

print(f"Train set: {X_train.shape[0]:,} students, {X_train.shape[1]} features")
print(f"Test set:  {X_test.shape[0]:,} students")

# ============================================
# STEP 1: Hyperparameter Tuning
# ============================================
print(f"\nRunning Hyperparameter Tuning...")
print("(This process may take some time depending on your hardware...)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Use 20% of training data for tuning to optimize speed
X_tune, _, y_tune, _ = train_test_split(
    X_train, y_train,
    test_size=0.8,
    random_state=42,
    stratify=y_train
)

# Define parameter grids for the models
param_grids = {
    'Decision Tree': (
        DecisionTreeClassifier(random_state=42),
        {'max_depth': [3, 5, 7],
         'min_samples_split': [2, 5, 10]}
    ),
    'Logistic Regression': (
        LogisticRegression(random_state=42, max_iter=1000),
        {'C': [0.01, 0.1, 1, 10],
         'penalty': ['l2']}
    ),
    'Random Forest': (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {'n_estimators': [100, 200],
         'max_depth': [5, 7],
         'max_features': ['sqrt', 'log2']}
    ),
    'AdaBoost': (
        AdaBoostClassifier(random_state=42),
        {'n_estimators': [100, 200],
         'learning_rate': [0.1, 1.0]}
    ),
    'XGBoost': (
        XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
        {'n_estimators': [100, 200],
         'max_depth': [3, 5, 7],
         'learning_rate': [0.01, 0.1, 0.2],
         'subsample': [0.8, 1.0]}
    ),
    'LightGBM': (
        LGBMClassifier(random_state=42, verbosity=-1),
        {'n_estimators': [100, 200],
         'max_depth': [3, 5, 7],
         'learning_rate': [0.01, 0.1, 0.2]}
    ),
}

best_params = {}
for name, (model, params) in param_grids.items():
    print(f"   Tuning {name}...")
    gs = GridSearchCV(
        model, params,
        cv=cv, scoring='accuracy',
        n_jobs=-1, verbose=0
    )
    gs.fit(X_tune, y_tune)
    best_params[name] = gs.best_params_
    print(f"   Best params for {name}: {gs.best_params_}")

# ============================================
# STEP 2: Model Training
# ============================================
print(f"\nTraining models with optimal parameters on full training set...")

models = {
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(
        random_state=42, **best_params['Decision Tree']),
    'Logistic Regression': LogisticRegression(
        random_state=42, max_iter=1000, **best_params['Logistic Regression']),
    'Random Forest': RandomForestClassifier(
        random_state=42, n_jobs=-1, **best_params['Random Forest']),
    'AdaBoost': AdaBoostClassifier(
        random_state=42, **best_params['AdaBoost']),
    'XGBoost': XGBClassifier(
        random_state=42, eval_metric='logloss',
        verbosity=0, **best_params['XGBoost']),
    'LightGBM': LGBMClassifier(
        random_state=42, verbosity=-1, **best_params['LightGBM']),
}

# Create a Voting Ensemble using the top boosting and bagging models
models['Ensemble (Voting)'] = VotingClassifier(
    estimators=[
        ('xgb', models['XGBoost']),
        ('lgbm', models['LightGBM']),
        ('rf',  models['Random Forest'])
    ],
    voting='soft'
)

# ============================================
# STEP 3: Evaluation
# ============================================
print(f"\nMODEL PERFORMANCE RESULTS:")
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
print("-" * 75)

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)

    results[name] = {
        'Accuracy': acc, 'Precision': prec,
        'Recall': rec, 'F1': f1, 'AUC': auc,
        'model': model
    }

    print(f"{name:<25} {acc:>10.3f} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f} {auc:>10.3f}")

# ============================================
# STEP 4: Identify Best Model
# ============================================
print(f"\n{'='*75}")
best_name = max(results, key=lambda x: results[x]['AUC'])
best      = results[best_name]
print(f"WINNING MODEL: {best_name}")
print(f"   Accuracy:  {best['Accuracy']:.3f}")
print(f"   Precision: {best['Precision']:.3f}")
print(f"   Recall:    {best['Recall']:.3f}")
print(f"   F1 Score:  {best['F1']:.3f}")
print(f"   AUC ROC:   {best['AUC']:.3f}")

# ============================================
# STEP 5: Save Results
# ============================================
# Prepare dataframe for export (excluding the model objects themselves)
results_df = pd.DataFrame({
    k: {m: v for m, v in vals.items() if m != 'model'}
    for k, vals in results.items()
}).T

output_results_path = os.path.join(BASE_PATH, "model_results.csv")
results_df.to_csv(output_results_path)

print(f"\nPerformance metrics saved to: {output_results_path}")
print(f"\nModel training and evaluation process completed.")