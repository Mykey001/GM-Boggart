#!/usr/bin/env python3
"""Quick test of 30m features predictive power."""
import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

# Load features
feat_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/features"
X_train = pd.read_parquet(os.path.join(feat_dir, "X_train.parquet"))
y_train = pd.read_parquet(os.path.join(feat_dir, "y_train.parquet")).iloc[:, 0]
X_test = pd.read_parquet(os.path.join(feat_dir, "X_test.parquet"))
y_test = pd.read_parquet(os.path.join(feat_dir, "y_test.parquet")).iloc[:, 0]
X_holdout = pd.read_parquet(os.path.join(feat_dir, "X_holdout.parquet"))
y_holdout = pd.read_parquet(os.path.join(feat_dir, "y_holdout.parquet")).iloc[:, 0]

# Fill NaN and convert all to numeric
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)
X_holdout = X_holdout.fillna(0)

# Convert all columns to numeric
for df in [X_train, X_test, X_holdout]:
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

print("=== FEATURE IMPORTANCE TEST ===")
print(f"Train target rate: {y_train.mean():.3f}")
print(f"Test target rate: {y_test.mean():.3f}")
print(f"Holdout target rate: {y_holdout.mean():.3f}")

# Test single feature: mfe_mae_ratio_30m
print("\n--- Single Feature: mfe_mae_ratio_30m ---")
for name, X, y in [("Train", X_train, y_train), ("Test", X_test, y_test), ("Holdout", X_holdout, y_holdout)]:
    if "mfe_mae_ratio_30m" in X.columns:
        auc = roc_auc_score(y, X["mfe_mae_ratio_30m"])
        print(f"  {name} AUC: {auc:.4f}")

# Test logistic regression with all features
print("\n--- Logistic Regression (all 30m features) ---")
lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
tscv = TimeSeriesSplit(n_splits=5)
cv_auc = cross_val_score(lr, X_train, y_train, cv=tscv, scoring="roc_auc")
print(f"  CV AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

lr.fit(X_train, y_train)
for name, X, y in [("Train", X_train, y_train), ("Test", X_test, y_test), ("Holdout", X_holdout, y_holdout)]:
    proba = lr.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, proba)
    print(f"  {name} AUC: {auc:.4f}")

# Test LightGBM
print("\n--- LightGBM (all 30m features) ---")
import lightgbm as lgb
lgbm = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.03, max_depth=3,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
    reg_lambda=5.0, random_state=42, n_jobs=8, verbose=-1
)
cv_auc = cross_val_score(lgbm, X_train, y_train, cv=tscv, scoring="roc_auc")
print(f"  CV AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

lgbm.fit(X_train, y_train)
for name, X, y in [("Train", X_train, y_train), ("Test", X_test, y_test), ("Holdout", X_holdout, y_holdout)]:
    proba = lgbm.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, proba)
    print(f"  {name} AUC: {auc:.4f}")

# Feature importance
print("\n--- Top 10 Feature Importances (LightGBM) ---")
importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": lgbm.feature_importances_
}).sort_values("importance", ascending=False)
print(importance.head(10).to_string(index=False))

# Heuristic baseline: MFE/MAE < 0.5
print("\n--- Heuristic: Exit if MFE/MAE < 0.5 at 30m ---")
for name, X, y in [("Test", X_test, y_test), ("Holdout", X_holdout, y_holdout)]:
    pred = (X["mfe_mae_ratio_30m"] < 0.5).astype(int)
    # If pred=1 (exit early): P/L = current_pl_30m * oz
    # If pred=0 (hold): P/L = actual P/L
    # For now just check accuracy
    acc = (pred == y).mean()
    print(f"  {name} Accuracy: {acc:.4f}")
    print(f"  {name} Pred distribution: {pred.mean():.3f} exit early")