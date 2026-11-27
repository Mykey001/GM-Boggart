#!/usr/bin/env python3
"""Build 30-minute progression features from M1 data for each trade."""
import pandas as pd
import numpy as np
import os
import json
from datetime import timedelta

# ============================================================
# LOAD DATA
# ============================================================
print("Loading trade log...")
trades = pd.read_csv("C:/Users/MYCkey98/Downloads/fonding and edge/backtest_trades.csv")
trades["entry"] = pd.to_datetime(trades["entry"])
trades["exit"] = pd.to_datetime(trades["exit"])

print("Loading M1 data...")
m1 = pd.read_csv("C:/Users/MYCkey98/Downloads/fonding and edge/XAUUSDm_M1_202301022301_202611250507.csv",
                  sep="\t", header=0, names=["d","t","o","h","l","c","tv","v","sp"])
m1["ts"] = pd.to_datetime(m1["d"] + " " + m1["t"], format="%Y.%m.%d %H:%M:%S")
m1 = m1.sort_values("ts").reset_index(drop=True)

print(f"M1 bars: {len(m1)} from {m1['ts'].min()} to {m1['ts'].max()}")

# ============================================================
# LOAD SPLIT INDICES
# ============================================================
split_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/splits"
train_idx = np.load(os.path.join(split_dir, "train_2425_idx.npy"))
test_idx = np.load(os.path.join(split_dir, "test_2023_idx.npy"))
holdout_idx = np.load(os.path.join(split_dir, "holdout_2026_idx.npy"))

# ============================================================
# COMPUTE 30-MINUTE WINDOW FEATURES
# ============================================================
print("\nComputing 30-minute features for each trade...")

def compute_30m_features(trade_row, m1_df):
    """Compute features from M1 window [entry, entry+30min]."""
    entry_ts = trade_row["entry"]
    exit_ts = trade_row["exit"]
    direction = trade_row["dir"]  # 1 = BUY, -1 = SELL
    entry_price = trade_row["entry_px"]
    oz = trade_row["oz"]  # 30 or 60

    # Define 30-minute window
    window_end = entry_ts + timedelta(minutes=30)

    # Get M1 bars in [entry, entry+30min) - strict, no forward look
    mask = (m1_df["ts"] >= entry_ts) & (m1_df["ts"] < window_end)
    window = m1_df[mask].copy()

    if len(window) < 10:  # Need minimum bars
        return None

    # Price arrays
    highs = window["h"].values
    lows = window["l"].values
    closes = window["c"].values
    opens = window["o"].values

    # ---- MFE / MAE at 30m ----
    if direction == 1:  # BUY (reverse long)
        mfe_30m = (highs - entry_price).max()
        mae_30m = (entry_price - lows).max()
        current_pl_30m = closes[-1] - entry_price
    else:  # SELL (reverse short)
        mfe_30m = (entry_price - lows).max()
        mae_30m = (highs - entry_price).max()
        current_pl_30m = entry_price - closes[-1]

    # Avoid division by zero
    mae_abs = max(abs(mae_30m), 1e-10)
    mfe_mae_ratio = mfe_30m / mae_abs

    # ---- Returns & Volatility ----
    log_rets = np.diff(np.log(closes))
    if len(log_rets) > 1:
        rv_30m = np.sum(log_rets**2)
        skew_30m = pd.Series(log_rets).skew() if len(log_rets) > 2 else 0
        kurt_30m = pd.Series(log_rets).kurtosis() if len(log_rets) > 3 else 0
    else:
        rv_30m = skew_30m = kurt_30m = 0

    # Down share
    down_share_30m = (np.diff(closes) < 0).mean() if len(closes) > 1 else 0.5

    # Wick asymmetry
    upper_wicks = highs - np.maximum(opens, closes)
    lower_wicks = np.minimum(opens, closes) - lows
    wick_asym_30m = (upper_wicks - lower_wicks).mean() / (highs - lows).mean() if (highs - lows).mean() > 0 else 0

    # Leverage effect (neg ret vol / pos ret vol)
    neg_rets = log_rets[log_rets < 0]
    pos_rets = log_rets[log_rets > 0]
    leverage_30m = (neg_rets.std() / pos_rets.std()) if len(pos_rets) > 1 and len(neg_rets) > 1 and pos_rets.std() > 0 else 1.0

    # ---- Distance to target / loss limit ----
    # Target: $100 per basket = $100 / oz per basket
    # 0.1 lot * 3 legs * 100 oz = 30 oz per trade at base
    # Target $/oz = $100 / oz_per_basket
    target_per_oz = 100.0 / oz  # $/oz
    loss_limit_per_oz = 1000.0 / oz  # $/oz

    dist_to_target = target_per_oz - current_pl_30m
    dist_to_loss = current_pl_30m + loss_limit_per_oz  # distance to -loss_limit

    # Normalize by entry price
    price_scale = entry_price / 10000.0  # Normalize to ~0.2-0.5 range

    features = {
        # Core progression (KEY PREDICTORS)
        "mfe_30m": mfe_30m,
        "mae_30m": -abs(mae_30m),  # Negative
        "mfe_mae_ratio_30m": mfe_mae_ratio,
        "current_pl_30m": current_pl_30m,

        # Normalized (price-invariant)
        "mfe_30m_norm": mfe_30m / entry_price,
        "mae_30m_norm": -abs(mae_30m) / entry_price,
        "current_pl_30m_norm": current_pl_30m / entry_price,
        "mfe_mae_ratio_30m": mfe_mae_ratio,  # Already ratio

        # Distances
        "dist_to_target_30m": dist_to_target,
        "dist_to_loss_30m": dist_to_loss,
        "dist_to_target_norm": dist_to_target / entry_price,
        "dist_to_loss_norm": dist_to_loss / entry_price,

        # Volatility at 30m
        "rv_30m": rv_30m,
        "rv_30m_norm": rv_30m / (price_scale**2),
        "skew_30m": skew_30m,
        "kurt_30m": kurt_30m,
        "down_share_30m": down_share_30m,
        "wick_asym_30m": wick_asym_30m,
        "leverage_30m": leverage_30m,

        # Window quality
        "bars_in_window": len(window),
        "window_complete": len(window) >= 25,  # ~25 of 30 expected
    }

    return features


# ============================================================
# PROCESS ALL TRADES
# ============================================================
print("Processing trades...")
all_features = []
failed = 0

for idx, trade in trades.iterrows():
    feats = compute_30m_features(trade, m1)
    if feats is None:
        failed += 1
        # Fill with NaN
        feats = {k: np.nan for k in [
            "mfe_30m", "mae_30m", "mfe_mae_ratio_30m", "current_pl_30m",
            "mfe_30m_norm", "mae_30m_norm", "current_pl_30m_norm",
            "dist_to_target_30m", "dist_to_loss_30m",
            "dist_to_target_norm", "dist_to_loss_norm",
            "rv_30m", "rv_30m_norm", "skew_30m", "kurt_30m",
            "down_share_30m", "wick_asym_30m", "leverage_30m",
            "bars_in_window", "window_complete"
        ]}
    feats["trade_idx"] = idx
    all_features.append(feats)

features_df = pd.DataFrame(all_features)
print(f"Completed: {len(features_df)} trades, {failed} failed")

# Merge with trades
features_df = features_df.set_index("trade_idx")
trades_with_features = trades.join(features_df, how="left")

# Label
trades_with_features["target_hit"] = (trades_with_features["reason"] == "target").astype(int)

# Save
feat_dir = "C:/Users/MYCkey98/Downloads/fonding and edge/ml_project/features"
os.makedirs(feat_dir, exist_ok=True)

trades_with_features.to_parquet(os.path.join(feat_dir, "trades_with_30m_features.parquet"))
print(f"Saved to {feat_dir}/trades_with_30m_features.parquet")

# ============================================================
# SPLIT FEATURES
# ============================================================
# Feature columns (exclude metadata)
exclude_cols = ["entry", "exit", "reason", "target_hit", "entry_px", "oz", "pl", "mae", "mfe",
                "dur_min", "balance", "entry_price", "target_hit"]
feature_cols = [c for c in trades_with_features.columns if c not in exclude_cols]

X = trades_with_features[feature_cols]
y = trades_with_features["target_hit"]

# Split
X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
X_holdout, y_holdout = X.iloc[holdout_idx], y.iloc[holdout_idx]

# Save splits
X_train.to_parquet(os.path.join(feat_dir, "X_train.parquet"))
y_train.to_frame().to_parquet(os.path.join(feat_dir, "y_train.parquet"))
X_test.to_parquet(os.path.join(feat_dir, "X_test.parquet"))
y_test.to_frame().to_parquet(os.path.join(feat_dir, "y_test.parquet"))
X_holdout.to_parquet(os.path.join(feat_dir, "X_holdout.parquet"))
y_holdout.to_frame().to_parquet(os.path.join(feat_dir, "y_holdout.parquet"))

# Feature dictionary
feature_dict = pd.DataFrame({
    "feature": feature_cols,
    "description": [f"30m feature: {c}" for c in feature_cols],
    "available_at": "entry+30min"
})
feature_dict.to_csv(os.path.join(feat_dir, "feature_dictionary.csv"), index=False)

print(f"\nFeature matrix: {X.shape[1]} features")
print(f"Train: {X_train.shape}, Test: {X_test.shape}, Holdout: {X_holdout.shape}")
print(f"Train target rate: {y_train.mean():.3f}")
print(f"Test target rate: {y_test.mean():.3f}")
print(f"Holdout target rate: {y_holdout.mean():.3f}")

# Check for NaN
nan_counts = X.isna().sum()
if nan_counts.any():
    print(f"\nNaN counts (top 10):")
    print(nan_counts[nan_counts > 0].sort_values(ascending=False).head(10))
else:
    print("\nNo NaN values in feature matrix.")