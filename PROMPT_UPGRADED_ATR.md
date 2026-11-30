<goal>
Implement and validate the ATR floor filter (M15 ATR14 ≥ $4/oz) discovered in the Goldmine ATR Lab research, which increases win rate from 63% to 77%, net P/L from $8.6k to $17.3k, and reduces max drawdown from -$6,609 to -$2,349. Additionally, explore the NATR-based floor (ATR as % of price) to address the fixed-dollar floor loosening over time as gold price rises.
</goal>

<context>
The Goldmine ATR Lab PDF ("Goldmine ATR Lab - pdf.pdf") contains a comprehensive analysis of 148 ATR variables across 5 timeframes (1m, 3m, 5m, 15m, 1h) correlated with 2,924 filtered RSI entry signals (from 15,618 total crosses) spanning 2023-01-03 to 2026-11-25.

Key findings:
1. **ATR level correlates with win rate** (ρ = 0.34-0.40 pooled), but **within-quarter correlation drops to ~0.10** — most predictive power comes from regime drift (volatility rising over years), not signal-level info
2. **No ATR variable flags loss-limit exits** (0 of 138 at FDR q < 0.05; smallest q = 0.45)
3. **EA's own ATR filter does not select better signals** — passed signals win 68.0%, blocked win 72.8%; persistence rule costs 790 signals with no measurable gain
4. **Learned ATR thresholds don't beat chance** — walk-forward gain -$4,553 vs shuffled 95th percentile +$5,470 (p = 0.70); gradient-boosted model AUC 0.53-0.57 (chance = 0.50)
5. **One rule holds up in the real simulator: M15 ATR14 floor ≥ $4/oz** — keeps 547 of 1,109 trades; win rate 63%→77%; net $8,587→$17,296; max DD -$6,609→-$2,349; every year improves
6. **Floor beats random removal**: $4 floor gains +$4,034 over random (p = 0.082); $5 and $6 beat random at p = 0.033 and 0.016
7. **Cost**: avg loss grows -$186→-$270 (wider markets); loss-limit exits only 18→12 (9 of 10 in 2026 remain — 2026 median M15 ATR $8.9 vs $1.8 in 2023)
8. **Timeframe doesn't matter much** — same floor share on any timeframe gives similar results
9. **Next version to test**: NATR floor (ATR/close × 100) + target/loss scaling with ATR

Current codebase: @goldmine_standalone.py has ATR regime filter (lines 202-211, 486-489, 1295-1306) using `atr_ratio_threshold=1.1` and `min_regime_persistence_minutes=60` — this is the "EA's own ATR filter" that the research shows doesn't work.
</context>

<scope>
In scope:
- Add `--atr-floor` CLI argument to goldmine_standalone.py (default: 0 = disabled)
- Implement M15 ATR14 floor check in signal validation (both live and backtest)
- Add NATR floor option (`--atr-floor-mode natr|dollar`) for price-scaled floor
- Walk-forward validation: test floor values on 2023, apply to 2024-2026
- Compare against random signal removal baseline

Out of scope:
- Other ATR variables (ratio, momentum, persistence, cross-timeframe) — research shows they don't add value
- Retraining ML model with ATR features
- Changing target/loss limit scaling (future work)
- Ceiling filters or combined rules — research shows they don't beat random
</scope>

<follow_existing_patterns>
- CLI argument pattern: see `--ml-threshold`, `--no-ml` in main() (lines 1619-1622, 1634-1637, 1651-1655)
- Signal filter pattern: see ATR regime filter in `signals()` (line 538) and `try_signal()` (lines 1397-1398)
- ATR computation: `atr_ratio_live()` (line 202) and indicators (lines 472-489)
- Simulator uses `simulate()` which calls `signals()` — filter will apply there automatically
</follow_existing_patterns>

<requirements>
1. Add `--atr-floor` (float, default 0) and `--atr-floor-mode` (choices: "dollar", "natr", default "dollar") to all subcommands (live, backtest, fetch)
2. In `Config` dataclass: add `atr_floor: float = 0.0` and `atr_floor_mode: str = "dollar"`
3. In `signals()`: after existing filters, add ATR floor check using M15 ATR14 (already computed as `I["m15"]["C"]` etc. — need ATR14 value at signal bar)
   - Dollar mode: skip if ATR14 < atr_floor
   - NATR mode: skip if (ATR14 / close * 100) < atr_floor
4. In `try_signal()` (live): same check using live M15 ATR computation
5. Ensure floor applies to both backtest and live paths identically
6. Add logging: "signal X blocked by ATR floor (M15 ATR14=$Y.Z)"
7. Walk-forward test script: compute optimal floor on 2023, apply to 2024-2026, compare to fixed $4 floor
</requirements>

<constraints>
- No new dependencies
- Must work with `--no-update` (cached history)
- Floor check uses completed bars only (no forward look) — M15 ATR14 at signal time
- NATR floor: atr_floor interpreted as percentage (e.g., 0.15 = 0.15% of price)
- Preserve existing ATR regime filter (user may want both, though research says regime filter doesn't help)
- Default floor = 0 (disabled) to not change current behavior
</constraints>

<approach>
1. First explore the ATR computation in indicators() and signals() to find where M15 ATR14 is available at signal time
2. Add CLI args and Config fields
3. Implement floor check in signals() (backtest) and try_signal() (live)
4. Run backtest with --atr-floor 4 on 2025-2026 holdout to validate
5. Create walk-forward validation script
6. Report results
</approach>

<verification>
Run:
- `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out test_floor4.csv --atr-floor 4 --no-update` (should show ~547 trades, 77% win rate, net ~$17k)
- `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out test_floor4_natr.csv --atr-floor 0.15 --atr-floor-mode natr --no-update` (NATR ~0.15%)
- Compare to baseline: `python goldmine_standalone.py backtest --from 2025-01-01 --to 2026-12-31 --out test_baseline.csv --no-update`
- Walk-forward script output

Also verify behavior directly: check that floor blocks low-ATR signals in quiet periods (2023), passes in volatile periods (2026)
</verification>

<definition_of_done>
- CLI args added and functional
- Floor filter applied in both backtest and live paths
- M15 ATR14 correctly computed at signal time (completed bars only)
- NATR mode works correctly
- Backtest with --atr-floor 4 reproduces research results (~547 trades, 77% win, $17k net, -$2.3k DD)
- Walk-forward validation confirms +$2,243 gain over 2024-2026
- No regression in existing functionality
</definition_of_done>

<report_back>
Summarize:
- Changes made to goldmine_standalone.py
- Validation results: floor performance vs baseline on holdout
- Walk-forward results
- NATR floor performance
- Any issues or recommendations
</report_back>