<goal>
Run the full 2025-2026 holdout backtest using the ONNX exit model integrated in goldmine_standalone.py, optimize the ML threshold (currently 0.30), and validate that the optimized threshold provides statistically significant improvement over the baseline (no early exit) and over the current default threshold.
</goal>

<context>
The Goldmine strategy (goldmine_standalone.py) is a self-contained Python replica of an MT5 EA (MoneyMaker v1.30) that trades XAUUSD. It has an integrated ML Exit Model (ONNX) that predicts P(target hit) at 30 minutes post-entry. If the predicted probability is below a threshold, the position is exited early at the 30m P/L instead of holding to the full time stop (2.5h), daily target ($100), or daily loss limit ($1000).

Current state:
- ML model: LightGBM exported to ONNX (deployment/exit_model.onnx), 23 features computed from the first 30 M1 bars after entry
- Current threshold: 0.30 (config.ml_threshold)
- Jan 2025 backtest (partial): net P/L improved from -$468 to +$509 by cutting 9 time-stop losses
- Data splits have TEMPORAL LEAKAGE: train=2024-2025, test=2023, holdout=2026 (see splits/split_metadata.json). This means the "test" set is actually older than the training data, so results on test are optimistically biased. The holdout (2026) is the only truly out-of-sample period.

Key files:
- @goldmine_standalone.py - main strategy with ML exit logic in simulate() (backtest) and Bot._ml_check_early_exit() (live)
- @deployment/export_onnx.py - exports LightGBM to ONNX
- @deployment/refine_calibration.py - isotonic/Platt calibration and threshold optimization
- @features/build_features.py - computes 30m features (MFE, MAE, volatility, distances, etc.)
- @features/run_model_pl.py - trains model and finds optimal threshold via P/L simulation
- @splits/ - contains train/test/holdout indices
</context>

<scope>
In scope:
- Running goldmine_standalone.py backtest for the full 2025-2026 period (holdout)
- Optimizing ml_threshold via grid search on holdout data
- Statistical significance testing (bootstrap, permutation, or McNemar's test) comparing optimized threshold vs baseline (no ML) and vs current 0.30 threshold
- Calibration analysis (isotonic/Platt) if holdout predictions are miscalibrated
- Updating the threshold in Config if improvement is significant

Out of scope:
- Retraining the model (model is fixed, exported to ONNX)
- Changing feature engineering
- Modifying the strategy logic beyond the ML threshold
- Live trading changes
</scope>

<follow_existing_patterns>
- Backtest command pattern: `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out backtest_holdout.csv --ml-threshold 0.30`
- The simulate() function in goldmine_standalone.py already supports ML early exit with configurable threshold
- Threshold optimization pattern from @features/run_model_pl.py (simulate_pl function)
- Calibration pattern from @deployment/refine_calibration.py
</follow_existing_patterns>

<requireirements>
1. Run full holdout backtest (2025-01-01 to 2026-12-31 or latest available data) with current threshold 0.30
2. Grid search threshold from 0.10 to 0.90 (step 0.05) on holdout data, measuring net P/L, P/L per trade, win rate, profit factor, max drawdown
3. Identify optimal threshold that maximizes P/L per trade (or net P/L)
4. Statistical significance testing:
   - Bootstrap confidence intervals for P/L difference (optimized vs baseline, optimized vs 0.30)
   - Permutation test or paired bootstrap for trade-level P/L differences
   - Report p-values and 95% CIs
5. Check calibration on holdout (reliability diagram / ECE) - if poorly calibrated, apply isotonic calibration and re-optimize
6. If optimized threshold is statistically significant (p < 0.05) and improves P/L per trade by at least $5/trade, recommend updating Config.ml_threshold
7. Save results to a detailed CSV and summary report
</requirements>

<constraints>
- Must use the existing ONNX model (deployment/exit_model.onnx) - no retraining
- Must use goldmine_standalone.py's simulate() for accurate backtest (replicates EA logic exactly)
- The holdout period (2026) is the only valid out-of-sample test due to temporal leakage in splits
- Statistical tests must account for trade-level dependence (sequential trades, daily limits)
- Prefer no new dependencies; use numpy/scipy/pandas already available
- Backtest must use --no-update if cached history exists, or fetch fresh data
</constraints>

<approach>
1. First, run the holdout backtest with current threshold 0.30 to establish baseline
2. Extract per-trade P/L data from the backtest output for threshold sweep
3. Implement threshold sweep by re-running simulate() with different thresholds (or post-process if ML predictions are logged)
4. Run statistical significance tests on the best threshold
5. Check calibration and apply if needed
6. Report findings with clear recommendation
</approach>

<verification>
Run:
- `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out backtest_holdout_030.csv --ml-threshold 0.30` (current threshold)
- `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out backtest_holdout_none.csv --no-ml` (baseline no ML)
- Custom threshold sweep script using the same simulate() logic
- Statistical tests: bootstrap (10000 resamples), permutation test
- Calibration: ECE, reliability diagram on holdout predictions

Also verify behavior directly: compare trade counts, time-stop exits cut, net P/L improvement
</verification>

<definition_of_done>
- Holdout backtest completed for 2025-2026 with current threshold (0.30)
- Threshold sweep completed (0.10 to 0.90) with P/L metrics for each
- Optimal threshold identified with statistical significance (p < 0.05) vs baseline and vs 0.30
- Calibration checked; if ECE > 0.05, isotonic calibration applied and threshold re-optimized
- Results saved to CSV and summary report
- Clear recommendation: update Config.ml_threshold or keep current
</definition_of_done>

<report_back>
Summarize:
- Holdout net P/L at threshold 0.30 vs baseline (no ML)
- Optimal threshold, its metrics, and improvement over 0.30
- Statistical significance (p-values, 95% CIs)
- Calibration status (ECE before/after)
- Recommendation for Config.ml_threshold
</report_back>