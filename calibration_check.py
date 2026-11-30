#!/usr/bin/env python3
"""Check calibration of ML model on holdout predictions."""
import pandas as pd
import numpy as np
import os
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

# Load data
feat_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/features"
model_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/models"

X_train = pd.read_parquet(os.path.join(feat_dir, "X_train.parquet"))
y_train = pd.read_parquet(os.path.join(feat_dir, "y_train.parquet")).iloc[:, 0]
X_holdout = pd.read_parquet(os.path.join(feat_dir, "X_holdout.parquet"))
y_holdout = pd.read_parquet(os.path.join(feat_dir, "y_holdout.parquet")).iloc[:, 0]

# Convert to numeric
for df in [X_train, X_holdout]:
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

# Load base model
base_model = lgb.Booster(model_file=os.path.join(model_dir, "best_model.txt"))

# Get predictions
proba_train = base_model.predict(X_train)
proba_holdout = base_model.predict(X_holdout)

# ECE function
def ece_score(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0
    for i in range(n_bins):
        mask = binids == i
        if mask.sum() > 0:
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return ece

print("=== CALIBRATION ON HOLDOUT (2026) ===")
print(f"Holdout target rate: {y_holdout.mean():.3f}")
print(f"Holdout mean predicted prob: {proba_holdout.mean():.3f}")

print(f"\nBefore calibration:")
print(f"  Holdout ECE: {ece_score(y_holdout, proba_holdout):.4f}")
print(f"  Holdout Brier: {brier_score_loss(y_holdout, proba_holdout):.4f}")

# Reliability diagram
print("\n=== RELIABILITY DIAGRAM (10 bins) ===")
bins = np.linspace(0, 1, 11)
binids = np.digitize(proba_holdout, bins) - 1
for i in range(10):
    mask = binids == i
    if mask.sum() > 0:
        bin_center = (bins[i] + bins[i+1]) / 2
        emp_rate = y_holdout[mask].mean()
        count = mask.sum()
        print(f"  Bin {bin_center:.1f}: n={count}, pred={bin_center:.3f}, actual={emp_rate:.3f}, diff={emp_rate - bin_center:+.3f}")

# Isotonic calibration
iso_reg = IsotonicRegression(out_of_bounds='clip')
iso_reg.fit(proba_train, y_train)
cal_holdout = iso_reg.predict(proba_holdout)

print(f"\nAfter isotonic calibration:")
print(f"  Holdout ECE: {ece_score(y_holdout, cal_holdout):.4f}")
print(f"  Holdout Brier: {brier_score_loss(y_holdout, cal_holdout):.4f}")

# Platt scaling
platt = LogisticRegression(solver='lbfgs')
platt.fit(proba_train.reshape(-1, 1), y_train)
platt_holdout = platt.predict_proba(proba_holdout.reshape(-1, 1))[:, 1]

print(f"\nAfter Platt scaling:")
print(f"  Holdout ECE: {ece_score(y_holdout, platt_holdout):.4f}")
print(f"  Holdout Brier: {brier_score_loss(y_holdout, platt_holdout):.4f}")

# Check if calibration changes threshold optimization
print("\n=== THRESHOLD OPTIMIZATION WITH CALIBRATED PROBABILITIES ===")

# Load trades for P/L simulation
trades = pd.read_parquet(os.path.join(feat_dir, "trades_with_30m_features.parquet"))
trades_holdout = trades.loc[X_holdout.index]

def simulate_pl(trades_df, pred_proba, threshold):
    pls = []
    for idx, trade in trades_df.iterrows():
        p_target = pred_proba[idx] if idx in pred_proba else 0.5
        if p_target >= threshold:
            pls.append(trade["pl"])
        else:
            pl_30m = trade["current_pl_30m"] * trade["oz"] if not pd.isna(trade["current_pl_30m"]) else trade["pl"]
            pls.append(pl_30m)
    return np.array(pls)

for name, proba in [("Raw", proba_holdout), ("Isotonic", cal_holdout), ("Platt", platt_holdout)]:
    best_ev = -np.inf
    best_thr = 0.3
    for thr in np.arange(0.1, 0.9, 0.05):
        pl = simulate_pl(trades_holdout, pd.Series(proba, index=X_holdout.index), thr)
        if pl.mean() > best_ev:
            best_ev = pl.mean()
            best_thr = thr
    pl_best = simulate_pl(trades_holdout, pd.Series(proba, index=X_holdout.index), best_thr)
    print(f"{name}: Best threshold={best_thr:.2f}, P/L=${pl_best.mean():.2f}/trade, Net=${pl_best.sum():,.0f}")