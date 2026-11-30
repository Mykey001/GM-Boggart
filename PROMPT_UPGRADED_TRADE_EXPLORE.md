<goal>
Add a "Trade Explore" tab to the Streamlit app that lets users inspect individual trades bar-by-bar with configurable lookback/lookforward windows and multi-timeframe chart views. Users can select any trade from the backtest results, see the price action (OHLC bars) around the entry/exit with a configurable number of bars before and after, and optionally overlay bars from a different timeframe (e.g., M1 trade with M5/M15 context bars).
</goal>

<context>
The repo contains a professional Streamlit trading app (`streamlit_goldmine_app.py`, ~1000 lines) with 6 tabs: Overview, Backtest, Regime Analysis, Chart Analysis, Live Trading, Settings. The backtest runs against cached M1 data from MT5 (`GMStandalone_M1_XAUUSDm.npz` — 1.7M bars, columns: time, open, high, low, close, tick_volume, spread). Trades are produced by `goldmine_standalone.py` (validated replica of the MoneyMaker EA) and stored in session state as DataFrames with columns: entry, exit, dir, entry_px, pl, mae, mfe, dur_min, regime_at_entry, boost, lot, oz, reason, balance.

The M1 cache is loaded via `goldmine_standalone.load_history()` which returns dict arrays (ts, tm, o, h, l, c, tv, sp). There's no existing multi-timeframe aggregation in the Streamlit app, but `goldmine_standalone.indicators()` uses `agg()` to create M3/M5/M15/H1 bars internally via numba-accelerated `_agg()`.
</context>

<scope>
In scope:
- New "🔍 Trade Explore" tab (insert after Chart Analysis, before Live Trading)
- Trade selector dropdown populated from `st.session_state.gm_backtest_trades`
- Main chart: Plotly candlestick/OHLC of M1 bars around the selected trade (configurable lookback/lookforward)
- Timeframe selector: M1 (base), M3, M5, M15, H1 — re-aggregate from cached M1 on demand
- Overlay mode: show base timeframe bars + optionally a higher timeframe as background context (e.g., M1 candles with M15 trend ribbon)
- Trade markers: vertical lines + annotations for entry/exit, colored by P/L
- Info panel: trade metadata (regime, filters passed, boost, MAE/MFE, duration, etc.)
- Synchronized crosshair/tooltip showing exact OHLC at hover
- Re-use `goldmine_standalone.agg()` / `_agg()` for aggregation (import the module)

Out of scope:
- Modifying `goldmine_standalone.py` (only import its functions)
- Changing the backtest engine or trade schema
- Real-time/live trade exploration (backtest trades only)
- Persisting user preferences beyond session
</scope>

<follow_existing_patterns>
- Follow the tab structure in `streamlit_goldmine_app.py:634-637` — add a 7th tab constant and `with tab_explore:` block
- Reuse the existing color scheme (`--gold`, `--up`, `--down`, `--card`, `--bg`) and metric-card styling
- Use `@st.cache_data` for any expensive re-aggregation (keyed by timeframe + window bounds)
- Follow the chart pattern in `price_chart_with_regime()` (Plotly `make_subplots` or `go.Figure` with dark theme)
- Import `goldmine_standalone` as `gm` (already done at line 50) and call `gm.agg()` / `gm._agg()` for timeframe conversion
- Load M1 data once via a cached helper (similar to `_build_regime_df()` at line 422)
</follow_existing_patterns>

<requirements>
1. **Trade Selector**: Dropdown showing "Trade #N | YYYY-MM-DD HH:MM | DIR | Regime | P/L" for each trade in `gm_backtest_trades` (filtered view). Default to most recent trade.
2. **Timeframe Controls** (sidebar or top of tab):
   - Base timeframe: selectbox [M1, M3, M5, M15, H1] — the resolution of the main candles
   - Lookback bars: number_input (default 30, range 10-200) — bars BEFORE entry
   - Lookforward bars: number_input (default 30, range 10-200) — bars AFTER exit
   - Context timeframe (optional): selectbox [None, M3, M5, M15, H1] — higher-TF overlay (e.g., M15 trend background)
3. **Main Chart**:
   - Candlestick trace for base timeframe bars spanning `[entry - lookback_bars, exit + lookforward_bars]`
   - Vertical dashed lines at entry/exit with annotations (entry price, exit price, P/L)
   - Color candles: green/red by close vs open; highlight the entry bar distinctly
   - If context timeframe selected: add a second y-axis or shaded background showing higher-TF trend (e.g., M15 close line or regime-colored rectangles)
   - Dark theme matching existing charts (`plot_bgcolor="#1a1d24"`, `paper_bgcolor="#1a1d24"`)
4. **Trade Info Panel** (below or beside chart):
   - Metric cards: Entry/Exit time, Direction, Lot/Oz, Entry/Exit price, P/L, MAE, MFE, Duration, Regime, Boost, Exit reason
   - Filter verdicts table (ATR, RSI extreme, Trend, EMA, POC, ATR Floor — from the signals DataFrame if available)
5. **Data Loading**:
   - Cache M1 data via `@st.cache_data` function returning the `gm.load_history()` dict
   - Cache aggregated bars per (timeframe, start_idx, end_idx) to avoid recomputation
   - Use `gm.agg(d, tf_minutes)` where `tf_minutes` ∈ {3, 5, 15, 60}
6. **Edge Cases**:
   - Handle trades near data boundaries (clip lookback/lookforward)
   - Handle empty/invalid trade selection gracefully
   - Show loading spinner while aggregating
</requirements>

<constraints>
- No new dependencies (Plotly, pandas, numpy, streamlit, goldmine_standalone already available)
- Keep aggregation fast: use existing numba `_agg()` from goldmine_standalone; cache results
- Memory: M1 cache is 1.7M bars × 8 arrays ≈ 100 MB — don't duplicate unnecessarily
- The `gm.agg()` expects the dict from `gm.load_history()` — ensure we pass the right structure
- Time alignment: `gm.agg()` returns `gidx` mapping each M1 bar to its higher-TF bar index; use this to slice correctly
- Respect the existing session state keys and config dict structure
</constraints>

<approach>
1. Add a cached `_load_m1_data()` helper that calls `gm.load_history()` with the current sidebar config (or a fixed reasonable default) and returns the dict arrays.
2. Add a cached `_aggregate_tf(m1_dict, tf_minutes, start_idx, end_idx)` that calls `gm.agg(m1_dict, tf_minutes)` and slices the returned arrays to the requested window.
3. Add the 7th tab constant and `with tab_explore:` block after Chart Analysis.
4. Inside the tab: render trade selector, timeframe controls, then main chart + info panel in a 2-column layout (chart 70%, info 30%).
5. For context timeframe overlay: compute higher-TF bars for the same window and add as a secondary trace (line for close, or colored rects for regime if regime_df available).
6. Verify by running the app, selecting a trade, changing timeframes, and confirming bars align with known entry/exit prices.
</approach>

<verification>
Run: `streamlit run streamlit_goldmine_app.py` (no formal test suite exists)
Manual checks:
1. Backtest tab → run a backtest → Trade Explore tab appears populated
2. Select a trade → chart shows M1 candles around entry/exit with correct prices
3. Change base timeframe to M5 → candles re-aggregate correctly (5× fewer bars)
4. Enable context timeframe M15 → higher-TF line/ribbon appears aligned
5. Lookback/lookforward sliders expand/contract window correctly
6. Info panel shows all trade fields matching the backtest trade log
7. No console errors; performance acceptable (<2s for re-aggregation)
</verification>

<definition_of_done>
- Trade Explore tab added and functional
- All requirements 1-6 satisfied
- Verification steps pass
- No regression in existing tabs
- Code follows existing style and conventions
</definition_of_done>

<report_back>
Summarize: what files changed, key functions added, any assumptions made, and any follow-up items (e.g., adding the signals DataFrame to session state for filter verdicts).
</report_back>