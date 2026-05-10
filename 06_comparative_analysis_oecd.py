"""
06_comparative_analysis_oecd.py
===============================
Performs a comparative analysis by training and evaluating models 
separately for OECD and non-OECD student groups.
Saves results to results_oecd.csv and results_nonoecd.csv.
"""

import pandas as pd
import numpy as np
import os
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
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

def run_models(df_group, group_name):
    print(f"\n{'='*60}")
    print(f"GROUP: {group_name}")

    X = df_group[feature_cols]
    y = df_group['STEM_TARGET']

    # Normalization
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=feature_cols
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2,
        random_state=42, stratify=y
    )

    print(f"   Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"{'='*60}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Tuning subset for speed (20% of training data)
    X_tune, _, y_tune, _ = train_test_split(
        X_train, y_train, test_size=0.8,
        random_state=42, stratify=y_train
    )

    param_grids = {
        'Decision Tree': (
            DecisionTreeClassifier(random_state=42),
            {'max_depth': [3, 5, 7], 'min_samples_split': [2, 5, 10]}
        ),
        'Logistic Reg': (
            LogisticRegression(random_state=42, max_iter=1000),
            {'C': [0.01, 0.1, 1, 10], 'penalty': ['l2']}
        ),
        'Random Forest': (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {'n_estimators': [100, 200], 'max_depth': [5, 7]}
        ),
        'AdaBoost': (
            AdaBoostClassifier(random_state=42),
            {'n_estimators': [100, 200], 'learning_rate': [0.1, 1.0]}
        ),
        'XGBoost': (
            XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
            {'n_estimators': [100, 200], 'max_depth': [3, 5, 7],
             'learning_rate': [0.01, 0.1, 0.2]}
        ),
        'LightGBM': (
            LGBMClassifier(random_state=42, verbosity=-1),
            {'n_estimators': [100, 200], 'max_depth': [3, 5, 7],
             'learning_rate': [0.01, 0.1, 0.2]}
        ),
    }

    best_params = {}
    for name, (model, params) in param_grids.items():
        gs = GridSearchCV(model, params, cv=cv,
                          scoring='accuracy', n_jobs=-1, verbose=0)
        gs.fit(X_tune, y_tune)
        best_params[name] = gs.best_params_

    # Initialize models with optimized parameters
    models = {
        'Naive Bayes':   GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42,
                            **best_params['Decision Tree']),
        'Logistic Reg':  LogisticRegression(random_state=42,
                            max_iter=1000, **best_params['Logistic Reg']),
        'Random Forest': RandomForestClassifier(random_state=42,
                            n_jobs=-1, **best_params['Random Forest']),
        'AdaBoost':      AdaBoostClassifier(random_state=42,
                            **best_params['AdaBoost']),
        'XGBoost':       XGBClassifier(random_state=42,
                            eval_metric='logloss', verbosity=0,
                            **best_params['XGBoost']),
        'LightGBM':      LGBMClassifier(random_state=42,
                            verbosity=-1, **best_params['LightGBM']),
    }

    # Advanced Ensembles
    models['Ensemble Voting'] = VotingClassifier(
        estimators=[
            ('xgb',  models['XGBoost']),
            ('lgbm', models['LightGBM']),
            ('rf',   models['Random Forest']),
        ], voting='soft'
    )

    models['Hybrid Stacking'] = StackingClassifier(
        estimators=[
            ('lgbm', models['LightGBM']),
            ('xgb',  models['XGBoost']),
            ('lr',   models['Logistic Reg']),
        ],
        final_estimator=LogisticRegression(random_state=42, max_iter=1000),
        cv=5, n_jobs=-1
    )

    print(f"\n{'Model':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 60)

    group_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        yp  = model.predict(X_test)
        ypr = model.predict_proba(X_test)[:, 1]
        
        acc  = accuracy_score(y_test, yp)
        prec = precision_score(y_test, yp)
        rec  = recall_score(y_test, yp)
        f1   = f1_score(y_test, yp)
        auc  = roc_auc_score(y_test, ypr)
        
        print(f"   {name:<23} {acc:.3f}  {prec:.3f}  {rec:.3f}  {f1:.3f}  {auc:.3f}")
        group_results[name] = {
            'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1': f1, 'AUC': auc
        }

    best_model_name = max(group_results, key=lambda x: group_results[x]['AUC'])
    print(f"\nWINNER: {group_name} -- Best Model: {best_model_name}")
    print(f"   AUC: {group_results[best_model_name]['AUC']:.3f}")

    # Export Group Results
    output_name = f"results_{group_name.lower().replace('-', '')}.csv"
    pd.DataFrame(group_results).T.to_csv(os.path.join(BASE_PATH, output_name))
    
    return group_results

# ============================================
# SPLIT: OECD vs. NON-OECD
# ============================================
df_oecd    = df[df['OECD'] == 1.0].reset_index(drop=True)
df_nonoecd = df[df['OECD'] == 0.0].reset_index(drop=True)

results_oecd    = run_models(df_oecd,    "OECD")
results_nonoecd = run_models(df_nonoecd, "non-OECD")

# ============================================
# FINAL COMPARISON TABLE
# ============================================
results_global = {
    'Naive Bayes':     {'Accuracy': 0.709},
    'Decision Tree':   {'Accuracy': 0.729},
    'Logistic Reg':    {'Accuracy': 0.757},
    'Random Forest':   {'Accuracy': 0.747},
    'AdaBoost':        {'Accuracy': 0.772},
    'XGBoost':         {'Accuracy': 0.789},
    'LightGBM':        {'Accuracy': 0.790},
    'Ensemble Voting': {'Accuracy': 0.787},
    'Hybrid Stacking': {'Accuracy': 0.791},
}

print(f"\n{'='*75}")
print(f"COMPARISON SUMMARY: GLOBAL vs OECD vs non-OECD (Accuracy)")
print(f"{'='*75}")
print(f"{'Model':<25} {'Global':>8} {'OECD':>8} {'non-OECD':>8}")
print(f"{'-'*55}")

for name in results_global.keys():
    g = results_global[name]['Accuracy']
    o = results_oecd[name]['Accuracy']
    j = results_nonoecd[name]['Accuracy']
    print(f"{name:<25} {g:>8.3f} {o:>8.3f} {j:>8.3f}")

print(f"\nComparative analysis results saved successfully.")