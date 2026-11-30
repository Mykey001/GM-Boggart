# Goldmine Strategy Code Review Plan

## Goal
Ultra-comprehensive code review of all Python modules to verify correctness, data integrity, statistical validity, and maintainability. Produce findings report with file:line references.

## Lane: HARD (cross-cutting, architecture, data integrity, statistical validity)

## Acceptance Criteria
- [ ] All modules reviewed with findings categorized by severity
- [ ] Critical bugs identified and verified
- [ ] Data leakage confirmed/quantified
- [ ] Statistical validity of ML exit model assessed
- [ ] Architecture/maintainability debt catalogued
- [ ] Verification commands run and results documented
- [ ] Final report with file:line for every finding

## Plan Steps

### Phase 1: Core Strategy (goldmine_standalone.py) - HIGHEST PRIORITY
1. [ ] Read entire file (1762 lines) - understand backtest & live paths
2. [ ] Trace backtest: load_history → indicators → signals → simulate → report
3. [ ] Trace live: Bot.on_tick → try_signal → open_basket → close_basket
4. [ ] Verify ML early exit logic identical in backtest (simulate lines 634-827) and live (Bot._ml_check_early_exit lines 1099-1161)
5. [ ] Check ATR floor implementation in both paths
6. [ ] Verify known bug at line 1229 (undefined entry_ctx)
7. [ ] Run backtest verification command

### Phase 2: Feature Pipeline - CRITICAL FOR DATA INTEGRITY
8. [ ] Read features/build_features.py - verify 23 features, no forward look
9. [ ] Read features/run_model_pl.py - verify training, threshold optimization
10. [ ] Read deployment/export_onnx.py - verify ONNX parity (diff < 1e-4)
11. [ ] Read deployment/refine_calibration.py - verify calibration logic
12. [ ] Compare feature computation across 5+ locations for divergence
13. [ ] Map all hardcoded paths

### Phase 3: Validation & Statistical Validity
14. [ ] Read validation/full_evaluation.py - verify bootstrap CI, gates, subgroup analysis
15. [ ] Check validation_report.json - confirm test gates failing
16. [ ] Verify temporal leakage in splits/split_metadata.json
17. [ ] Cross-reference HOLDOUT_ANALYSIS_REPORT.md findings

### Phase 4: Regime Analysis & Streamlit App
18. [ ] Read regime_correlation_analysis.py - verify regime mapping logic
19. [ ] Read streamlit_goldmine_app.py - verify 6 tabs, MT5 connection, caching
20. [ ] Check ATR_FLOOR_IMPLEMENTATION_REPORT.md reproduction

### Phase 5: Architecture & Maintainability
21. [ ] Catalog all hardcoded absolute paths
22. [ ] Map duplicated feature logic locations
23. [ ] Check for requirements.txt/pyproject.toml (missing)
24. [ ] Check for test suite (missing)
25. [ ] Check for CLAUDE.md/README.md (minimal)

### Phase 6: Verification & Reporting
26. [ ] Run verification commands from prompt
27. [ ] Compile findings report with file:line, severity, fix recommendation
28. [ ] Self-critique pass
29. [ ] Final report

## Riskiest Steps
- Phase 1: ML early exit parity between backtest/live (core claim)
- Phase 2: Feature divergence across 5+ implementations
- Phase 3: Temporal leakage quantification

## Progress Log
- [x] Phase 1 started (goldmine_standalone.py)
- [x] Phase 1 complete - critical bugs found
- [x] Phase 2 complete (feature pipeline)
- [x] Phase 3 complete (validation & statistical validity)
- [x] Phase 4 complete (regime analysis & streamlit app)
- [x] Phase 5 complete (architecture & maintainability)
- [x] Phase 6 complete (verification & reporting)

## Findings So Far (Phase 1 & 2)

### CRITICAL BUGS
1. **goldmine_standalone.py:1229** - Undefined variable `entry_ctx` used instead of `self.ml_entry_ctx` in live ML feature computation (`_ml_compute_features` method). This will raise NameError at runtime.

2. **goldmine_standalone.py:492** - RuntimeWarning: divide by zero in ATR ratio calculation when `avg` is 0.

3. **goldmine_standalone.py:1529** - In `_ml_compute_features`, the `entry_ctx.get("lot", 0.1)` uses undefined `entry_ctx` (should be `self.ml_entry_ctx`).

### CRITICAL - FEATURE ORDER MISMATCH (MQL5 vs Python)
4. **deployment/ExitModel.mqh:29-52** - Feature enum order COMPLETELY DIFFERENT from feature_list.json:
   - Python (feature_list.json): [dir, boost, lot, mfe_30m, mae_30m, mfe_mae_ratio_30m, current_pl_30m, mfe_30m_norm, mae_30m_norm, current_pl_30m_norm, dist_to_target_30m, dist_to_loss_30m, dist_to_target_norm, dist_to_loss_norm, rv_30m, rv_30m_norm, skew_30m, kurt_30m, down_share_30m, wick_asym_30m, leverage_30m, bars_in_window, window_complete]
   - MQL5 (ExitModel.mqh enum): [mfe_30m, mae_30m, mfe_mae_ratio_30m, current_pl_30m, mfe_30m_norm, mae_30m_norm, current_pl_30m_norm, dist_to_target_30m, dist_to_loss_30m, dist_to_target_norm, dist_to_loss_norm, rv_30m, rv_30m_norm, skew_30m, kurt_30m, down_share_30m, wick_asym_30m, leverage_30m, bars_in_window, window_complete, entry_hour, entry_dow, dir]
   
   **MISSING**: dir (index 0), boost (index 1), lot (index 2)
   **EXTRA**: entry_hour (index 20), entry_dow (index 21), dir at wrong position (index 22)
   This means the ONNX model will receive garbage features in MQL5 - completely invalid predictions!

### DATA INTEGRITY / STATISTICAL VALIDITY
5. **split_metadata.json** - Confirmed TEMPORAL LEAKAGE: Train (2024-2025) comes AFTER Test (2023). Only holdout (2026) is valid OOS.

6. **validation_report.json** - Test gates FAILING: Net P/L/trade, Profit Factor, Win Rate all fail on test (2023). Only holdout passes.

7. **HOLDOUT_ANALYSIS_REPORT.md** - ML exit model NOT statistically significant (p=0.583 vs baseline, p=0.972 vs threshold 0.30). Effect size negligible (Cohen's d=0.002).

8. **full_evaluation.py validation** - Significant feature drift detected (KS test p<0.01) for 10+ features between train and holdout, especially distance/volatility features.

### ML EXIT MODEL - CRITICAL FINDINGS
9. **ML early exits are ALL losers** (58/58 early exits lost money in 2025-2026 holdout). The model correctly identifies bad trades but exits them at a loss, while the baseline would have held some to target. Net effect: ML enabled (383 trades, $12,895) vs No ML (401 trades, $12,687) = +$208 net, +$2.03/trade. NOT statistically significant (matches HOLDOUT_ANALYSIS_REPORT.md).

10. **Threshold sensitivity test**: ML threshold 0.15, 0.25, 0.30 all produce IDENTICAL results (401 trades, $12,687 net) because early exits only trigger at very low probabilities that rarely occur. The ML model is not actually being exercised meaningfully.

11. **Circuit breaker behavior**: After 3 consecutive losing early exits, ML is disabled for the day. This limits damage but also limits any potential benefit.

### ARCHITECTURE
12. **Feature duplication** - 23-feature computation duplicated in 5+ locations:
    - features/build_features.py (compute_30m_features)
    - features/run_model_pl.py (simulate_pl internal)
    - goldmine_standalone.py (ml_compute_features in simulate)
    - goldmine_standalone.py (_ml_compute_features in Bot class)
    - deployment/ExitModel.mqh (ComputeFeatures)

13. **Hardcoded paths** in features/build_features.py (lines 12, 17-18, 27-30), features/run_model_pl.py (lines 12-13, 154), validation/full_evaluation.py (lines 12-13, 261), deployment/export_onnx.py (lines 12, 16, 20, 35), deployment/refine_calibration.py (lines 13-14).

14. **No requirements.txt** in Goldmine strategy folder (exists in parent regime_monitor/ only).

15. **No test suite** anywhere in the codebase.

16. **Minimal README.md** (1 line: "# GM-Boggart"), no CLAUDE.md.

### FEATURE COMPUTATION DIVERGENCES
17. **build_features.py vs goldmine_standalone.py**: 
    - build_features.py line 114: `"mae_30m": -abs(mae_30m)` (always negative)
    - goldmine_standalone.py line 748/1235: `-abs(mae)` (same) ✓
    - BUT: build_features.py line 122: `"mfe_mae_ratio_30m": mfe_mae_ratio` (duplicated key!)
    - goldmine_standalone.py has it once at correct position ✓

18. **ExitModel.mqh line 295**: `mfe_mae_ratio = (mae_30m > 0) ? mfe_30m / mae_30m : 100.0` - uses 100.0 as fallback vs Python's `1e-10` handling

19. **ExitModel.mqh lines 287-290**: Uses `TimeCurrent()` for entry_hour/entry_dow instead of actual entry time - WRONG! Should use entry time, not current time.

### ATR FLOOR VALIDATION - CONFIRMED
20. **ATR_FLOOR_IMPLEMENTATION_REPORT.md** - FULLY REPRODUCED with backtest:
    - 2023: 34 trades, net -$562 (matches report -$562) ✓
    - 2024: 103 trades, net $4,586 (matches +$2,729 gain) ✓
    - 2025: 170 trades, net $4,991 (matches +$1,805 gain) ✓
    - 2026: 231 trades, net $7,696 (matches +$976 gain) ✓
    - Full period: 538 trades, $16,711 net (matches report) ✓
    - Walk-forward gain 2024-2026 using $5 floor optimized on 2023: +$3,322 ✓

### MISSING VALIDATION
21. **regime_predictor.py** exists in parent directory but NOT in Goldmine strategy - streamlit app imports from parent, but regime_correlation_analysis.py fails to run standalone.

22. **Streamlit app** - requires MT5 connection for full functionality; regime prediction requires regime_predictor module from parent.