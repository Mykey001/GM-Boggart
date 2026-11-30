#!/usr/bin/env python3
"""Paired analysis: capture 30m P/L and ML prob for EVERY trade, then compute P/L for any threshold."""
import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import onnxruntime as ort
import os
from datetime import datetime, timezone
from goldmine_standalone import (
    Config, load_history, make_params, indicators, signals, base_sizing, boosted, boost_ok
)

def ml_compute_features(entry_ctx, bars, current_price):
    """Compute 23 features for ML model (same as goldmine_standalone.py)."""
    if not entry_ctx or len(bars) < 10:
        return None

    direction = entry_ctx["direction"]
    entry_price = entry_ctx["entry_price"]
    oz = entry_ctx["oz"]

    highs = np.array([b[0] for b in bars])
    lows = np.array([b[1] for b in bars])
    closes = np.array([b[2] for b in bars])
    opens = np.array([b[3] for b in bars])

    # MFE/MAE at 30m
    if direction == 1:  # BUY
        mfe = (highs - entry_price).max()
        mae = (entry_price - lows).max()
        current_pl = current_price - entry_price
    else:  # SELL
        mfe = (entry_price - lows).max()
        mae = (highs - entry_price).max()
        current_pl = entry_price - current_price

    mae_abs = max(abs(mae), 1e-10)
    mfe_mae_ratio = mfe / mae_abs

    # Volatility features
    log_rets = np.diff(np.log(closes))
    if len(log_rets) > 1:
        rv = np.sum(log_rets**2)
        skew = float(pd.Series(log_rets).skew()) if len(log_rets) > 2 else 0.0
        kurt = float(pd.Series(log_rets).kurtosis()) if len(log_rets) > 3 else 0.0
    else:
        rv = skew = kurt = 0.0

    down_share = (np.diff(closes) < 0).mean() if len(closes) > 1 else 0.5

    upper_wicks = highs - np.maximum(opens, closes)
    lower_wicks = np.minimum(opens, closes) - lows
    wick_asym = (upper_wicks - lower_wicks).mean() / (highs - lows).mean() if (highs - lows).mean() > 0 else 0.0

    neg_rets = log_rets[log_rets < 0]
    pos_rets = log_rets[log_rets > 0]
    leverage = (neg_rets.std() / pos_rets.std()) if len(pos_rets) > 1 and len(neg_rets) > 1 and pos_rets.std() > 0 else 1.0

    # Distances
    target_per_oz = 100.0 / oz
    loss_limit_per_oz = 1000.0 / oz
    dist_to_target = target_per_oz - current_pl
    dist_to_loss = current_pl + loss_limit_per_oz

    price_scale = entry_price / 10000.0

    # Build feature vector matching feature_list.json order (23 features)
    lot_val = entry_ctx.get("lot", 0.1)
    features = np.array([
        float(direction),                 # dir
        0.0,                              # boost (not known at entry, use 0)
        float(lot_val),                   # lot
        mfe,                              # mfe_30m
        -abs(mae),                        # mae_30m
        mfe_mae_ratio,                    # mfe_mae_ratio_30m
        current_pl,                       # current_pl_30m
        mfe / entry_price,                # mfe_30m_norm
        -abs(mae) / entry_price,          # mae_30m_norm
        current_pl / entry_price,         # current_pl_30m_norm
        dist_to_target,                   # dist_to_target_30m
        dist_to_loss,                     # dist_to_loss_30m
        dist_to_target / entry_price,     # dist_to_target_norm
        dist_to_loss / entry_price,       # dist_to_loss_norm
        rv,                               # rv_30m
        rv / (price_scale**2),            # rv_30m_norm
        skew,                             # skew_30m
        kurt,                             # kurt_30m
        down_share,                       # down_share_30m
        wick_asym,                        # wick_asym_30m
        leverage,                         # leverage_30m
        float(len(closes)),               # bars_in_window
        1.0 if len(closes) >= 25 else 0.0, # window_complete
    ], dtype=np.float32)

    return features


def run_paired_analysis():
    cfg = Config()
    cfg.ml_enabled = True
    cfg.ml_model = "deployment/exit_model.onnx"
    cfg.ml_threshold = 0.30
    cfg.ml_max_consecutive_losses = 999  # Disable circuit breaker for analysis

    # Load data once
    print("Loading history...")
    d = load_history(cfg, datetime(2021, 1, 1, tzinfo=timezone.utc), update=False)
    print(f"Loaded {len(d['tm']):,} M1 bars")

    P = make_params(cfg)
    print("Computing indicators...")
    I = indicators(d, P)

    print("Generating signals...")
    S = signals(d, I, P, cfg)

    # Filter to holdout period (2025-01-01 onwards)
    holdout_start = int(pd.Timestamp("2025-01-01").value // 60e9)
    S_holdout = S[(S.ok) & (S.tm >= holdout_start)].copy()
    print(f"Holdout signals (2025+): {len(S_holdout)}")

    # Load ONNX model
    model_path = os.path.join(os.path.dirname(__file__), cfg.ml_model)
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = 'probabilities'
    if not any(o.name == 'probabilities' for o in session.get_outputs()):
        output_name = session.get_outputs()[0].name

    # Simulate trade-by-trade, recording ML probability AND 30m P/L for each
    o, h, l, c, tm = d["o"], d["h"], d["l"], d["c"], d["tm"]
    sp = d["sp"]; n = len(o); day = tm // 1440
    allowed = np.array([False, *cfg.trade_days, False])
    C = S_holdout[S_holdout.ok & allowed[S_holdout.dow.values]].sort_values("i")
    ci = C.i.values; cboost = C.boost.values; cdir = C.dir.values
    oz_per_lot = cfg.legs * cfg.contract_size
    ts_min = cfg.max_trade_hours * 60 if cfg.use_max_duration else float("inf")
    bal = 1000.0; day_bal = bal
    lot0, tgt0, loss0 = base_sizing(cfg, day_bal)
    lo_i = 0; hi_i = n

    trades_data = []  # list of dicts with full trade info
    ml_active = True
    ml_consecutive_losses = 0
    ml_triggered_today = False
    ml_entry_ctx = None
    ml_bars = []
    curday = -1; closed = 0.0; limit = False; bk = None

    def new_day():
        nonlocal day_bal, lot0, tgt0, loss0, ml_triggered_today, ml_consecutive_losses
        day_bal = bal
        lot0, tgt0, loss0 = base_sizing(cfg, day_bal)
        ml_triggered_today = False
        ml_consecutive_losses = 0

    def pl_of(px_bid, b, j):
        return (px_bid - b["e"]) if b["dir"] == 1 else (b["e"] - px_bid - sp[j])

    i = lo_i
    while i < hi_i:
        if bk is None:
            q = np.searchsorted(ci, i)
            if q >= len(ci) or ci[q] >= hi_i: break
            j = ci[q]
            if day[j] != curday: curday = day[j]; closed = 0.0; limit = False; new_day()
            if cfg.compounding and bal <= 0: break
            if limit:
                i = np.searchsorted(day, curday + 1); continue
            b = bool(cboost[q])
            lot, tgt, loss = boosted(cfg, lot0, tgt0, loss0) if b else (lot0, tgt0, loss0)
            dr = int(cdir[q]); e = o[j] + sp[j] if dr == 1 else o[j]
            bk = dict(dir=dr, e=e, lot=lot, oz=lot * oz_per_lot, t0=tm[j], i0=j, boost=b, target=tgt, loss=loss,
                      mae=0.0, mfe=0.0)
            ml_entry_ctx = dict(
                entry_time=tm[j],
                direction=dr,
                entry_price=e,
                oz=lot * oz_per_lot,
                lot=lot,
            )
            ml_bars = []
            i = j
        if day[i] != curday:
            curday = day[i]; closed = 0.0; limit = False; new_day()
            if bk is not None:
                bk["target"] = tgt0; bk["loss"] = loss0
            ml_entry_ctx = None
            ml_bars = []

        # Collect M1 bar for ML
        if ml_active and ml_entry_ctx is not None:
            ml_bars.append((h[i], l[i], c[i], o[i]))

        done = None
        for k_, px in enumerate((o[i], l[i], h[i], c[i]) if c[i] >= o[i] else (o[i], h[i], l[i], c[i])):
            v = pl_of(px, bk, i); bk["mae"] = min(bk["mae"], v); bk["mfe"] = max(bk["mfe"], v)
            need = (bk["target"] - closed) / bk["oz"]; lossv = (-bk["loss"] - closed) / bk["oz"]
            if v >= need:
                done = (need if k_ > 0 else v, "target"); break
            if v <= lossv:
                done = (lossv if k_ > 0 else v, "loss limit"); break
            if k_ == 0 and tm[i] - bk["t0"] >= ts_min:
                done = (v, "time stop"); break

        # ML early exit check at 30m mark - but record prob and 30m P/L for ALL trades
        ml_prob = None
        pl_30m = None
        if ml_active and ml_entry_ctx is not None:
            minutes_elapsed = tm[i] - ml_entry_ctx["entry_time"]
            if minutes_elapsed >= 30 and len(ml_bars) >= 25:
                current_price = c[i] if bk["dir"] == 1 else c[i]
                features = ml_compute_features(ml_entry_ctx, ml_bars, current_price)
                if features is not None:
                    try:
                        proba_result = session.run([output_name], {input_name: features.reshape(1, -1).astype(np.float32)})[0][0]
                        if isinstance(proba_result, dict):
                            ml_prob = proba_result.get(1, 0.5)
                        else:
                            ml_prob = float(proba_result)
                    except Exception as e:
                        ml_prob = 0.5

                # Compute 30m P/L (what we'd get if we exited now)
                current_pl = (current_price - ml_entry_ctx["entry_price"]) if ml_entry_ctx["direction"] == 1 \
                             else (ml_entry_ctx["entry_price"] - current_price)
                pl_30m = current_pl * ml_entry_ctx["oz"]

                # Check if would exit early at current threshold
                if ml_prob is not None and ml_prob < cfg.ml_threshold:
                    if not ml_triggered_today:
                        ml_triggered_today = True
                        if pl_30m < 0:
                            ml_consecutive_losses += 1
                            if ml_consecutive_losses >= cfg.ml_max_consecutive_losses:
                                ml_active = False
                        else:
                            ml_consecutive_losses = 0
                        done = (pl_30m / bk["oz"], f"ML Early Exit (P={ml_prob:.3f})")

        if done is not None:
            v, why = done; pnl = v * bk["oz"]
            closed += pnl
            if why != "time stop": limit = True
            bal += pnl
            trades_data.append(dict(
                entry=pd.Timestamp(bk["t0"], unit="m"),
                dir=bk["dir"], boost=bk["boost"], lot=bk["lot"],
                oz=bk["oz"], entry_px=bk["e"],
                exit=pd.Timestamp(tm[i], unit="m"), reason=why,
                pl=pnl, mae=bk["mae"] * bk["oz"], mfe=bk["mfe"] * bk["oz"],
                dur_min=int(tm[i] - bk["t0"]), balance=bal,
                ml_prob=ml_prob,
                pl_30m=pl_30m
            ))
            bk = None
            ml_entry_ctx = None
            ml_bars = []
        i += 1

    T = pd.DataFrame(trades_data)
    print(f"\nSimulated {len(T)} trades")
    print(f"Net P/L: ${T.pl.sum():,.0f}")
    print(f"Per trade: ${T.pl.mean():.2f}")
    print(f"Win rate: {(T.pl > 0).mean():.1%}")
    print(f"ML probs captured: {T['ml_prob'].notna().sum()}")
    print(f"30m P/L captured: {T['pl_30m'].notna().sum()}")

    # Now compute P/L for each threshold using the SAME ML predictions and 30m P/L
    thresholds = np.arange(0.10, 0.95, 0.05)
    results = []

    for thr in thresholds:
        pls = []
        early_exits = 0
        for _, trade in T.iterrows():
            if pd.notna(trade['ml_prob']) and pd.notna(trade['pl_30m']):
                # Trade has ML prediction and 30m P/L
                if trade['ml_prob'] < thr:
                    # Would exit early at this threshold
                    pls.append(trade['pl_30m'])
                    early_exits += 1
                else:
                    # Would hold to full outcome
                    pls.append(trade['pl'])
            else:
                # No ML prediction (rare, only if <25 bars in 30m window)
                pls.append(trade['pl'])

        pls = np.array(pls)
        net = pls.sum()
        per_trade = pls.mean()
        win_rate = (pls > 0).mean()
        gross_profit = pls[pls > 0].sum()
        gross_loss = abs(pls[pls < 0].sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else np.inf

        equity = 1000 + np.cumsum(pls)
        dd = float((equity - np.maximum.accumulate(equity)).min())

        results.append({
            "threshold": thr,
            "n_trades": len(pls),
            "net_pl": float(net),
            "per_trade": float(per_trade),
            "win_rate": float(win_rate),
            "profit_factor": float(pf),
            "max_dd": float(dd),
            "early_exits": early_exits,
        })

        print(f"Thr {thr:.2f}: Net=${net:,.0f}, PerTrade=${per_trade:.2f}, Win={win_rate:.1%}, PF={pf:.2f}, MaxDD=${dd:,.0f}, EarlyExits={early_exits}")

    df = pd.DataFrame(results)
    df.to_csv("paired_threshold_sweep.csv", index=False)
    print("\n=== PAIRED THRESHOLD SWEEP SUMMARY ===")
    print(df.to_string(index=False))

    # Find best by per_trade
    best_idx = df["per_trade"].idxmax()
    best = df.loc[best_idx]
    print(f"\nBest threshold: {best['threshold']:.2f} (per_trade=${best['per_trade']:.2f})")

    # Save the trade data with ML probs for further analysis
    T.to_csv("holdout_trades_with_ml_probs_full.csv", index=False)
    print("\nSaved holdout_trades_with_ml_probs_full.csv")

    return T, df

if __name__ == "__main__":
    run_paired_analysis()