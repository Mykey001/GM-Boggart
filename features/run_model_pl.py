#!/usr/bin/env python3
"""Run model with P/L simulation to find optimal threshold."""
import pandas as pd
import numpy as np
import os
import json
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

# Load features
feat_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/features"
X_train = pd.read_parquet(os.path.join(feat_dir, "X_train.parquet"))
y_train = pd.read_parquet(os.path.join(feat_dir, "y_train.parquet")).iloc[:, 0]
X_test = pd.read_parquet(os.path.join(feat_dir, "X_test.parquet"))
y_test = pd.read_parquet(os.path.join(feat_dir, "y_test.parquet")).iloc[:, 0]
X_holdout = pd.read_parquet(os.path.join(feat_dir, "X_holdout.parquet"))
y_holdout = pd.read_parquet(os.path.join(feat_dir, "y_holdout.parquet")).iloc[:, 0]

# Convert all columns to numeric
for df in [X_train, X_test, X_holdout]:
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

# Convert all columns to numeric
for df in [X_train, X_test, X_holdout]:
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

# Load full trades data for P/L simulation
trades = pd.read_parquet(os.path.join(feat_dir, "trades_with_30m_features.parquet"))
trades = trades.loc[X_train.index.union(X_test.index).union(X_holdout.index)]

# Fill NaN and convert
for df in [X_train, X_test, X_holdout]:
    df = df.fillna(0)
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

# Train LightGBM
print("Training LightGBM...")
lgbm = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.03, max_depth=3,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
    reg_lambda=5.0, random_state=42, n_jobs=8, verbose=-1
)
lgbm.fit(X_train, y_train)

# Get predictions
proba_test = lgbm.predict_proba(X_test)[:, 1]
proba_holdout = lgbm.predict_proba(X_holdout)[:, 1]

# P/L Simulation Function
def simulate_pl(trades_df, pred_series, threshold):
    """Simulate P/L with model decisions."""
    pls = []
    for idx, trade in trades_df.iterrows():
        p_target = pred_series.loc[idx] if idx in pred_series.index else 0.5
        if p_target >= threshold:
            # Hold - use actual full P/L
            pls.append(trade["pl"])
        else:
            # Exit early at 30m - use 30m P/L
            pl_30m = trade["current_pl_30m"] * trade["oz"] if not pd.isna(trade["current_pl_30m"]) else trade["pl"]
            pls.append(pl_30m)
    return np.array(pls)

# Test thresholds
thresholds = np.arange(0.3, 0.9, 0.05)
print("=== THRESHOLD OPTIMIZATION (Test 2023) ===")
print(f"{'Thresh':<8} {'Exit%':<8} {'Net P/L':<12} {'P/L per trade':<14} {'Win%':<8} {'Profit Factor':<14} {'Max DD':<10}")
print("-"*90)

proba_test_series = pd.Series(proba_test, index=X_test.index)
proba_holdout_series = pd.Series(proba_holdout, index=X_holdout.index)

best_ev = -np.inf
best_thr = 0.5

for thr in thresholds:
    pl_test = simulate_pl(trades.loc[X_test.index], proba_test_series, thr)

    net = pl_test.sum()
    per_trade = pl_test.mean()
    win_rate = (pl_test > 0).mean()
    gross_profit = pl_test[pl_test > 0].sum()
    gross_loss = abs(pl_test[pl_test < 0].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else np.inf

    # Max drawdown
    equity = 1000 + np.cumsum(pl_test)
    dd = (equity - np.maximum.accumulate(equity)).min()

    exit_pct = (pd.Series(proba_test, index=X_test.index) < thr).mean()

    print(f"{thr:<8.2f} {exit_pct:<8.1%} ${net:<11,.0f} ${per_trade:<13.2f} {win_rate:<7.1%} {pf:<13.2f} ${dd:<9,.0f}")

    if per_trade > best_ev:
        best_ev = per_trade
        best_thr = thr

print(f"\nBest threshold on Test: {best_thr:.2f} (P/L per trade: ${best_ev:.2f})")

# Evaluate on Holdout with best threshold
print(f"\n=== HOLDOUT (2026) with threshold {best_thr:.2f} ===")
pl_holdout = simulate_pl(trades.loc[X_holdout.index], proba_holdout_series, best_thr)

net = pl_holdout.sum()
per_trade = pl_holdout.mean()
win_rate = (pl_holdout > 0).mean()
gross_profit = pl_holdout[pl_holdout > 0].sum()
gross_loss = abs(pl_holdout[pl_holdout < 0].sum())
pf = gross_profit / gross_loss if gross_loss > 0 else np.inf
equity = 1000 + np.cumsum(pl_holdout)
dd = (equity - np.maximum.accumulate(equity)).min()

print(f"Net P/L: ${net:,.0f}")
print(f"P/L per trade: ${per_trade:.2f}")
print(f"Win rate: {win_rate:.1%}")
print(f"Profit Factor: {pf:.2f}")
print(f"Max DD: ${dd:,.0f}")

# Compare to baseline (always hold)
print(f"\n=== BASELINE COMPARISON ===")
# Baseline on test
baseline_test = trades.loc[X_test.index]["pl"].values
print(f"Test 2023 - Baseline: ${baseline_test.sum():,.0f} total, ${baseline_test.mean():.2f}/trade")
print(f"Test 2023 - Model:    ${pl_test.sum():,.0f} total, ${pl_test.mean():.2f}/trade")
print(f"Test 2023 - Improvement: ${pl_test.sum() - baseline_test.sum():,.0f} total, ${pl_test.mean() - baseline_test.mean():.2f}/trade")

baseline_holdout = trades.loc[X_holdout.index]["pl"].values
print(f"Holdout 2026 - Baseline: ${baseline_holdout.sum():,.0f} total, ${baseline_holdout.mean():.2f}/trade")
print(f"Holdout 2026 - Model:    ${pl_holdout.sum():,.0f} total, ${pl_holdout.mean():.2f}/trade")
print(f"Holdout 2026 - Improvement: ${pl_holdout.sum() - baseline_holdout.sum():,.0f} total, ${pl_holdout.mean() - baseline_holdout.mean():.2f}/trade")

# Heuristic baseline: MFE/MAE < 0.5
print(f"\n=== HEURISTIC BASELINE (MFE/MAE < 0.5) ===")
for name, X, idx in [("Test", X_test, X_test.index), ("Holdout", X_holdout, X_holdout.index)]:
    pred_heur = (X["mfe_mae_ratio_30m"] < 0.5).astype(int)
    pl_heur = []
    for i in idx:
        trade = trades.loc[i]
        if pred_heur.loc[i] == 1:  # Exit early
            pl_heur.append(trade["current_pl_30m"] * trade["oz"] if not pd.isna(trade["current_pl_30m"]) else trade["pl"])
        else:
            pl_heur.append(trade["pl"])
    pl_heur = np.array(pl_heur)
    print(f"{name}: ${pl_heur.sum():,.0f} total, ${pl_heur.mean():.2f}/trade, Win: {(pl_heur>0).mean():.1%}")

# Save best model and threshold
model_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/models"
os.makedirs(model_dir, exist_ok=True)
lgbm.booster_.save_model(os.path.join(model_dir, "best_model.txt"))

with open(os.path.join(model_dir, "threshold.json"), "w") as f:
    json.dump({"threshold": float(best_thr), "optimized_on": "test_2023", "test_pnl_per_trade": float(best_ev)}, f)

with open(os.path.join(model_dir, "feature_list.json"), "w") as f:
    json.dump(list(X_train.columns), f)

print(f"\nModel saved to {model_dir}/")
print(f"Threshold: {best_thr:.2f}")