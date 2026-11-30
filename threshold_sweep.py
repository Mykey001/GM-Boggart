#!/usr/bin/env python3
"""Threshold sweep for ML exit model on holdout period (2025-2026)."""
import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from goldmine_standalone import (
    Config, load_history, make_params, indicators, signals, simulate, report
)
import argparse
import json
from datetime import datetime, timezone

def run_threshold_sweep():
    cfg = Config()
    cfg.ml_enabled = True
    cfg.ml_model = "deployment/exit_model.onnx"

    # Load data once
    print("Loading history...")
    d = load_history(cfg, datetime(2021, 1, 1, tzinfo=timezone.utc), update=False)
    print(f"Loaded {len(d['tm']):,} M1 bars")

    P = make_params(cfg)
    print("Computing indicators...")
    I = indicators(d, P)

    print("Generating signals...")
    S = signals(d, I, P, cfg)
    print(f"Total signals: {len(S)}, passing filters: {int(S.ok.sum())}")

    # Filter to holdout period (2025-01-01 onwards)
    holdout_start = int(pd.Timestamp("2025-01-01").value // 60e9)
    S_holdout = S[(S.ok) & (S.tm >= holdout_start)].copy()
    print(f"Holdout signals (2025+): {len(S_holdout)}")

    thresholds = np.arange(0.10, 0.95, 0.05)
    results = []

    for thr in thresholds:
        print(f"\n=== Threshold {thr:.2f} ===")
        cfg.ml_threshold = thr
        cfg.ml_max_consecutive_losses = 3

        T = simulate(d, S_holdout, cfg, start=holdout_start, balance=1000.0)

        if T.empty:
            print("  No trades")
            continue

        net = T.pl.sum()
        per_trade = T.pl.mean()
        win_rate = (T.pl > 0).mean()
        gross_profit = T.pl[T.pl > 0].sum()
        gross_loss = abs(T.pl[T.pl < 0].sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else np.inf

        equity = 1000 + T.pl.cumsum()
        dd = (equity - equity.cummax()).min()

        time_stops = (T.reason == "time stop").sum()
        early_exits = T.reason.str.startswith("ML Early Exit").sum()
        targets = (T.reason == "target").sum()
        loss_limits = (T.reason == "loss limit").sum()

        print(f"  Trades: {len(T)}, Net: ${net:,.0f}, Per trade: ${per_trade:.2f}")
        print(f"  Win: {win_rate:.1%}, PF: {pf:.2f}, MaxDD: ${dd:,.0f}")
        print(f"  Time stops: {time_stops}, Early exits: {early_exits}, Targets: {targets}, Loss limits: {loss_limits}")

        results.append({
            "threshold": thr,
            "n_trades": len(T),
            "net_pl": float(net),
            "per_trade": float(per_trade),
            "win_rate": float(win_rate),
            "profit_factor": float(pf),
            "max_dd": float(dd),
            "time_stops": int(time_stops),
            "early_exits": int(early_exits),
            "targets": int(targets),
            "loss_limits": int(loss_limits),
        })

        # Save per-trade P/L for statistical testing
        T.to_csv(f"backtest_thr_{thr:.2f}.csv", index=False)

    df = pd.DataFrame(results)
    df.to_csv("threshold_sweep_results.csv", index=False)
    print("\n=== THRESHOLD SWEEP SUMMARY ===")
    print(df.to_string(index=False))

    # Find best by per_trade
    best_idx = df["per_trade"].idxmax()
    best = df.loc[best_idx]
    print(f"\nBest threshold: {best['threshold']:.2f} (per_trade=${best['per_trade']:.2f})")

    return df

if __name__ == "__main__":
    run_threshold_sweep()