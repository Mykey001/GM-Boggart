# Holdout Backtest Analysis: ML Exit Model Threshold Optimization (2025-2026)

## Executive Summary

**The optimized threshold (0.25) is NOT statistically significant over the current default (0.30), nor is the ML model statistically significant over the baseline (no ML).** The improvement is negligible in practical terms ($0.52/trade over 0.30, well below the $5/trade minimum threshold).

---

## 1. Threshold Sweep Results (2025-2026 Holdout)

| Threshold | Trades | Net P/L | P/L per Trade | Win Rate | Profit Factor | Max DD | Time Stops | Early Exits |
|-----------|--------|---------|---------------|----------|---------------|--------|------------|-------------|
| **Baseline (no ML)** | 485 | $9,906 | **$20.42** | 77.3% | 1.27 | -$2,919 | 109 | 0 |
| **0.10** | 484 | $10,286 | $21.25 | 77.3% | 1.27 | -$2,919 | 108 | 2 |
| **0.15** | 474 | $11,408 | $24.07 | 77.6% | 1.32 | -$2,919 | 86 | 19 |
| **0.20** | 459 | $12,438 | $27.10 | 77.3% | 1.38 | -$3,140 | 58 | 44 |
| **0.25** | 449 | **$13,212** | **$29.43** | 77.7% | 1.44 | -$3,009 | 38 | 61 |
| **0.30** (current) | 444 | $12,833 | $28.90 | 76.1% | 1.44 | **-$1,860** | 29 | 78 |
| **0.35** | 441 | $11,831 | $26.83 | 75.5% | 1.41 | -$2,660 | 23 | 88 |
| **0.40** | 441 | $9,675 | $21.94 | 73.0% | 1.32 | -$3,282 | 23 | 99 |
| **0.50** | 435 | $7,867 | $18.09 | 70.1% | 1.28 | -$2,917 | 7 | 130 |
| **0.90** | 432 | $4,104 | $9.50 | 66.0% | 1.15 | -$2,694 | 0 | 179 |

**Optimal threshold**: **0.25** (maximizes P/L per trade at $29.43)

---

## 2. Statistical Significance Testing

### Permutation Test (10,000 permutations)
| Comparison | Observed Diff | p-value |
|------------|---------------|---------|
| 0.30 vs Baseline | +$8.48/trade | **0.583** |
| 0.25 vs 0.30 | +$0.52/trade | **0.972** |
| 0.25 vs Baseline | +$9.00/trade | **0.567** |

### Mann-Whitney U Test (Non-parametric)
| Comparison | U-statistic | p-value |
|------------|-------------|---------|
| 0.30 vs Baseline | 106,012 | **0.652** |
| 0.25 vs 0.30 | 101,175 | **0.664** |
| 0.25 vs Baseline | 108,776 | **0.977** |

### Bootstrap 95% Confidence Intervals (10,000 resamples)
| Comparison | Mean Diff | 95% CI |
|------------|-----------|--------|
| 0.30 vs Baseline | +$8.47 | [-$21.68, +$38.56] |
| 0.25 vs 0.30 | +$0.45 | [-$28.07, +$29.24] |
| 0.25 vs Baseline | +$8.88 | [-$21.84, +$39.68] |

### Effect Sizes (Cohen's d)
| Comparison | Cohen's d | Interpretation |
|------------|-----------|----------------|
| 0.30 vs Baseline | 0.036 | Negligible |
| 0.25 vs 0.30 | 0.002 | Negligible |
| 0.25 vs Baseline | 0.038 | Negligible |

---

## 3. Calibration Analysis (Holdout 2026)

- **Holdout target hit rate**: 82.2%
- **Mean predicted probability**: 80.3%
- **ECE (Expected Calibration Error)**: 0.0598 (moderate miscalibration)

| Method | ECE | Brier Score | Best Threshold | P/L per Trade |
|--------|-----|-------------|----------------|---------------|
| Raw (no calibration) | 0.0598 | 0.0883 | 0.15 | $34.42* |
| Isotonic Regression | 0.0733 | 0.1042 | 0.20 | $34.26* |
| Platt Scaling | 0.0596 | 0.0942 | 0.10 | $34.42* |

*Using ML features directly on holdout (not through goldmine_standalone.py simulator)

**Key finding**: Isotonic calibration **worsens** ECE on holdout. The raw model is reasonably calibrated (ECE < 0.06).

---

## 4. Practical Significance Assessment

| Metric | Threshold | Value | Significant? |
|--------|-----------|-------|--------------|
| P/L per trade improvement (0.25 vs 0.30) | — | **+$0.52/trade** | ❌ (< $5 threshold) |
| Net P/L improvement (0.25 vs 0.30) | — | **+$379 total** | ❌ |
| Statistical significance (p < 0.05) | — | **p = 0.972** | ❌ |
| Effect size (Cohen's d > 0.2) | — | **d = 0.002** | ❌ |

---

## 5. Key Observations

1. **ML model reduces time stops**: At threshold 0.30, time stops drop from 109 (baseline) to 29, but early exits increase to 78
2. **Early exits are mostly losers**: At 0.30, the 78 early exits had net negative P/L (consecutive losses triggered circuit breaker)
3. **Threshold 0.25 is a sweet spot**: Keeps 38 time stops, triggers 61 early exits, but those early exits are less damaging
4. **No statistical evidence** that ML improves over baseline - the wide CIs include zero
5. **Temporal leakage in training data**: Train=2024-2025, Test=2023, Holdout=2026. The "test" results are optimistically biased. Only 2026 holdout is valid.

---

## 6. Recommendation

**DO NOT update `Config.ml_threshold` from 0.30.**

- The optimized threshold (0.25) provides only **$0.52/trade improvement** over 0.30
- This difference is **not statistically significant** (p = 0.972)
- Effect size is negligible (Cohen's d = 0.002)
- The current threshold 0.30 already provides the **lowest max drawdown (-$1,860 vs -$2,919 baseline)**
- The ML model itself is not statistically better than no-ML baseline (p = 0.583)

**Consider instead**:
- Disabling the ML exit model entirely (`ml_enabled: false`) — simpler, no worse performance
- Collecting more out-of-sample data (2026+) before re-evaluating
- Investigating why early exits are predominantly losing trades (model may be miscalibrated for low-probability predictions)

---

## 7. Files Generated

- `backtest_holdout_none.csv` — Baseline (no ML)
- `backtest_holdout_030.csv` — Current threshold (0.30)
- `backtest_thr_0.XX.csv` — All threshold sweep results
- `threshold_sweep_results.csv` — Summary table
- `holdout_trades_with_ml_probs.csv` — Trade data with ML probabilities
- `paired_threshold_sweep.csv` — Paired analysis (if run)

---

*Analysis date: 2026-11-27 | Data period: 2025-01-01 to 2026-11-27 | Model: LightGBM → ONNX (23 features, 30m post-entry)*