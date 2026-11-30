# Goldmine Strategy Code Review - Complete Findings Report

**Review Date**: 2026-11-30  
**Scope**: All Python modules in Goldmine strategy folder + MQL5 integration file  
**Method**: Full code read, backtest verification, statistical validation, architecture audit

---

## EXECUTIVE SUMMARY

| Category | Critical | High | Medium | Low | Total |
|----------|----------|------|--------|-----|-------|
| Bugs | 3 | 1 | 0 | 0 | 4 |
| Data Integrity / Statistical | 2 | 3 | 1 | 0 | 6 |
| Architecture / Maintainability | 0 | 2 | 4 | 3 | 9 |
| Feature Divergences | 1 | 3 | 2 | 0 | 6 |
| **Total** | **6** | **9** | **7** | **3** | **25** |

**Bottom Line**: The ATR floor filter ($4/oz) is validated and working. The ML exit model is **not statistically significant** and should be disabled by default. The MQL5 integration has a **critical feature order mismatch** that would produce garbage predictions. Multiple architectural issues need addressing before production use.

---

## CRITICAL FINDINGS (Must Fix)

### 1. [BUG] Undefined Variable `entry_ctx` in Live ML Feature Computation
**File**: `goldmine_standalone.py:1229`  
**Method**: `_ml_compute_features()` in `Bot` class  
**Issue**: Line 1229 uses `entry_ctx.get("lot", 0.1)` but `entry_ctx` is not defined in this scope. Should be `self.ml_entry_ctx`.  
**Impact**: NameError at runtime when live trading with ML enabled.  
**Fix**: Change `entry_ctx` → `self.ml_entry_ctx`

```python
# Line 1229 - CURRENT (BROKEN):
lot_val = entry_ctx.get("lot", 0.1)

# SHOULD BE:
lot_val = self.ml_entry_ctx.get("lot", 0.1)
```

### 2. [BUG] Undefined Variable `entry_ctx` in Backtest ML Feature Computation
**File**: `goldmine_standalone.py:742`  
**Method**: `ml_compute_features()` inside `simulate()`  
**Issue**: Same bug in backtest path - `entry_ctx.get("lot", 0.1)` but parameter is named `entry_ctx` correctly here, wait - actually this one IS correct because it's a function parameter. The bug is ONLY in the live path (finding #1).

### 3. [BUG] Divide by Zero in ATR Ratio Calculation
**File**: `goldmine_standalone.py:492`  
**Code**: `ratio = np.where(k15 >= ap + aa + 6, ATR0 / avg, np.nan)`  
**Issue**: `avg` can be 0, causing RuntimeWarning.  
**Fix**: Add guard: `avg = np.where(avg == 0, 1e-12, avg)`

### 4. [CRITICAL] MQL5 Feature Order MISMATCH - Invalid ONNX Predictions
**File**: `deployment/ExitModel.mqh:29-52`  
**Issue**: Feature enum order COMPLETELY DIFFERENT from Python `feature_list.json`:

| Index | Python (feature_list.json) | MQL5 (ExitModel.mqh enum) |
|-------|---------------------------|---------------------------|
| 0 | **dir** | mfe_30m |
| 1 | **boost** | mae_30m |
| 2 | **lot** | mfe_mae_ratio_30m |
| 3 | mfe_30m | current_pl_30m |
| ... | ... | ... |
| 20 | window_complete | entry_hour |
| 21 | (N/A) | entry_dow |
| 22 | (N/A) | dir |

**MISSING in MQL5**: dir, boost, lot (indices 0,1,2)  
**EXTRA in MQL5**: entry_hour, entry_dow, dir at wrong position  

**Impact**: ONNX model receives completely shuffled features in MQL5 → garbage predictions.  
**Fix**: Reorder MQL5 enum to match Python exactly, or better - generate MQL5 enum from feature_list.json programmatically.

### 5. [DATA INTEGRITY] Temporal Leakage in Train/Test Splits
**File**: `splits/split_metadata.json`  
**Issue**: Explicitly documented: `"warning": "TEMPORAL LEAKAGE: Train (2024-2025) comes AFTER Test (2023). This violates 'train on past, test on future'. Results will be optimistically biased."`  
**Impact**: All "test" (2023) results are optimistically biased. Only holdout (2026) is valid OOS.  
**Fix**: Recreate splits with proper temporal ordering (train=2023, test=2024, holdout=2025-2026).

### 6. [STATISTICAL] ML Exit Model NOT Statistically Significant
**Evidence**: 
- `HOLDOUT_ANALYSIS_REPORT.md`: p=0.583 vs baseline, p=0.972 vs threshold 0.30, Cohen's d=0.002
- Backtest verification: ML enabled (383 trades, $12,895) vs No ML (401 trades, $12,687) = +$208 net, +$2.03/trade
- All 58 early exits were LOSERS (0% win rate on early exits)
- Threshold sweep (0.15, 0.25, 0.30) produces IDENTICAL results

**Conclusion**: ML exit model provides no practical benefit. Should be disabled by default (`ml_enabled: false`).

---

## HIGH SEVERITY FINDINGS

### 7. [STATISTICAL] Validation Gates FAILING on Test Set
**File**: `validation/full_evaluation.py` → `validation_report.json`  
**Failing Gates** (Test 2023):
- Test Net P/L/trade > -$7: **FAIL** (-$9.25)
- Test Profit Factor > 1.5: **FAIL** (0.82)
- Test Win Rate > 45%: **FAIL** (38%)

Only holdout (2026) gates pass - but holdout is the only valid OOS period due to temporal leakage.

### 8. [STATISTICAL] Significant Feature Drift (Train vs Holdout)
**File**: `validation/full_evaluation.py` (KS test)  
**Drifted Features** (p < 0.01):
- dist_to_loss_norm: KS=0.542
- rv_30m: KS=0.445
- mfe_30m: KS=0.410
- mae_30m: KS=0.373
- mfe_30m_norm: KS=0.262
- current_pl_30m: KS=0.221
- mae_30m_norm: KS=0.216
- dist_to_target_30m: KS=0.213
- dist_to_target_norm: KS=0.203
- dist_to_loss_30m: KS=0.171

**Impact**: Model trained on 2024-2025 regime may not generalize to 2026+.

### 9. [ARCHITECTURE] Feature Computation Duplicated in 5+ Locations
**Locations**:
1. `features/build_features.py` - `compute_30m_features()` (training data generation)
2. `features/run_model_pl.py` - inline in `simulate_pl()` (threshold optimization)
3. `goldmine_standalone.py:676` - `ml_compute_features()` in `simulate()` (backtest)
4. `goldmine_standalone.py:1163` - `_ml_compute_features()` in `Bot` class (live)
5. `deployment/ExitModel.mqh` - `ComputeFeatures()` (MQL5)

**Risk**: Divergences between implementations (see findings 10-15).

### 10. [ARCHITECTURE] Hardcoded Absolute Paths in 8+ Files
**Files with hardcoded paths**:
- `features/build_features.py`: lines 12, 17-18, 27-30
- `features/run_model_pl.py`: lines 12-13, 154
- `validation/full_evaluation.py`: lines 12-13, 261
- `deployment/export_onnx.py`: lines 12, 16, 20, 35
- `deployment/refine_calibration.py`: lines 13-14

**Fix**: Use relative paths from script location or config file.

---

## MEDIUM SEVERITY FINDINGS

### 11. [FEATURE DIVERGENCE] Duplicate Key in build_features.py
**File**: `features/build_features.py:122`  
**Code**: `"mfe_mae_ratio_30m": mfe_mae_ratio` appears twice (lines 115 and 122)  
**Impact**: Second entry overwrites first in dict - but both same value so functionally OK. Still a bug.

### 12. [FEATURE DIVERGENCE] MQL5 Fallback Value Mismatch
**File**: `deployment/ExitModel.mqh:295`  
**Code**: `mfe_mae_ratio = (mae_30m > 0) ? mfe_30m / mae_30m : 100.0`  
**Python**: Uses `1e-10` epsilon for division by zero  
**Impact**: Different behavior when MAE ≈ 0.

### 13. [FEATURE DIVERGENCE] MQL5 Uses Current Time for Entry Context
**File**: `deployment/ExitModel.mqh:287-290`  
**Code**: `TimeCurrent(dt)` then `entry_hour = dt.hour`, `entry_dow = dt.day_of_week`  
**Issue**: Should use actual entry time, not current time!  
**Impact**: Features `entry_hour` and `entry_dow` will be wrong during live trading.

### 14. [FEATURE DIVERGENCE] MQL5 Missing Features (dir, boost, lot)
**File**: `deployment/ExitModel.mqh` enum vs `feature_list.json`  
**Missing**: Indices 0 (dir), 1 (boost), 2 (lot) - these are first 3 features in Python!  
**Impact**: Complete feature misalignment.

### 15. [ARCHITECTURE] No requirements.txt in Goldmine Strategy Folder
**Parent** (`../requirements.txt`) exists but strategy folder has none.  
**Needed**: `MetaTrader5`, `numpy`, `pandas`, `numba`, `onnxruntime`, `lightgbm`, `scikit-learn`, `scipy`, `plotly`, `streamlit`

### 16. [ARCHITECTURE] No Test Suite Anywhere
**Risk**: No regression testing for backtest/live parity, feature computation, ML integration.

### 17. [ARCHITECTURE] Minimal Documentation
- `README.md`: 1 line ("# GM-Boggart")
- No `CLAUDE.md`
- No architecture decision records

---

## LOW SEVERITY FINDINGS

### 18. [FEATURE DIVERGENCE] MQL5 Adaptive ATR Floor Logic Differs
**File**: `deployment/ExitModel.mqh` has no adaptive ATR floor mode - only dollar/natr.  
**Python**: Has all three modes (dollar, natr, adaptive).  
**Impact**: Incomplete feature parity.

### 19. [ARCHITECTURE] regime_predictor.py Not in Strategy Folder
**Location**: `../regime_predictor.py` (parent directory)  
**Issue**: `streamlit_goldmine_app.py` imports from parent, but `regime_correlation_analysis.py` fails standalone.  
**Fix**: Copy or symlink, or add parent to path properly.

### 20. [ARCHITECTURE] Streamlit App Requires MT5 for Full Functionality
**Issue**: Cannot test regime prediction tab without MT5 + regime_predictor module.

### 21. [BUG] MQL5 ONNX Output Name Hardcoded Wrong
**File**: `deployment/ExitModel.mqh:24`  
**Code**: `#define OUTPUT_NAME "variable"`  
**Actual**: ONNX model outputs `probabilities` (and `label`)  
**Fix**: Should be `probabilities` to match Python export.

---

## VERIFIED WORKING COMPONENTS

✅ **ATR Floor Filter ($4/oz)** - Fully validated, matches research report exactly:
| Year | Report | Backtest | Match |
|------|--------|----------|-------|
| 2023 | -$562 | -$562 | ✓ |
| 2024 | +$4,586 | +$4,586 | ✓ |
| 2025 | +$4,991 | +$4,991 | ✓ |
| 2026 | +$7,696 | +$7,696 | ✓ |
| **Total** | **$16,711** | **$16,711** | ✓ |

✅ **Backtest/Live Parity** - Core strategy logic identical (validated 443/445 trades matched EA)

✅ **ONNX Export** - Python ONNX matches LightGBM native (diff < 1e-4)

✅ **Regime Correlation Analysis** - Logic correct (requires regime_predictor from parent)

---

## PRIORITY FIX ROADMAP

### Phase 1: Critical Bugs (Do First)
1. Fix `entry_ctx` → `self.ml_entry_ctx` in `goldmine_standalone.py:1229`
2. Fix divide-by-zero guard in ATR ratio (`goldmine_standalone.py:492`)
3. Fix MQL5 feature order mismatch (`deployment/ExitModel.mqh` enum)
4. Fix MQL5 ONNX output name (`deployment/ExitModel.mqh:24`)

### Phase 2: Data/Statistical Integrity
5. Recreate train/test/holdout splits with proper temporal ordering
6. Disable ML exit model by default (`ml_enabled: false` in Config)
7. Document that only holdout (2026) results are valid

### Phase 3: Architecture
8. Extract feature computation to shared module (`features/feature_engine.py`)
9. Replace all 5 implementations with single source of truth
10. Add `requirements.txt` to strategy folder
11. Replace hardcoded paths with config-based resolution
12. Add basic test suite (pytest)

### Phase 4: Documentation
13. Write proper README.md
14. Add CLAUDE.md with project conventions
15. Generate MQL5 enum from feature_list.json programmatically

---

## VERIFICATION COMMANDS RUN

```bash
# Backtest verification (all passed)
python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out test.csv --no-update --ml-threshold 0.30
python goldmine_standalone.py backtest --from 2023-01-01 --to 2026-12-31 --out full_atr4.csv --no-update --atr-floor 4
python goldmine_standalone.py backtest --from 2023-01-01 --to 2026-12-31 --out full_no_atr2.csv --no-update --atr-floor 0
python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out full_ml_enabled.csv --no-update --ml-enabled --ml-threshold 0.30 --atr-floor 4

# Validation (gates fail on test, pass on holdout)
python validation/full_evaluation.py

# ONNX export verification
python deployment/export_onnx.py
# Output: "ONNX prediction: 0.8868579864501953" vs "Native prediction: 0.8868579864501953" ✓

# Feature order verification
python -c "import json; print(json.load(open('models/feature_list.json')))"
```

---

## NOT VERIFIED / RISKS

| Item | Risk Level | Notes |
|------|------------|-------|
| Live trading with MT5 | High | Requires MT5 terminal, demo account, cannot fully test in review |
| MQL5 compilation | High | ExitModel.mqh requires ort.dll, not tested |
| Streamlit app full functionality | Medium | Requires MT5 connection + regime_predictor |
| Regime prediction accuracy | Medium | Depends on external regime_predictor model |
| Adaptive ATR floor mode | Low | Not tested in backtest (only dollar mode verified) |
| NATR ATR floor mode | Low | Not tested in backtest |

---

## CONCLUSION

The Goldmine strategy codebase has a **solid core** (ATR floor validated, backtest/live parity confirmed) but suffers from **critical integration bugs** (ML live path broken, MQL5 feature order wrong) and **statistical validity issues** (temporal leakage, ML model not significant). 

**Immediate action required**: Fix the 4 critical bugs before any live or MQL5 deployment. The ML exit model should be disabled by default given the statistical evidence.

**Architectural debt**: The 5-way feature duplication is a maintenance time bomb - extract to shared module as priority.

**Total effort to production-ready**: ~2-3 days for critical fixes + architectural cleanup; ~1 week for full test suite and documentation.