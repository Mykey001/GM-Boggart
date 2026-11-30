"""
Goldmine / MoneyMaker EA — Professional Streamlit Trading App
=============================================================

Tabs:
  1. Overview        — live status, key metrics, current regime
  2. Backtest        — run historical backtests, equity curve, trade list
  3. Regime Analysis — win-rate / P/L correlation by market regime,
                       regime × direction heatmap, filter impact
  4. Chart Analysis  — price chart with regime background + trade markers
  5. Live Trading    — connect MT5, dry-run / live, start / stop bot,
                       positions & trade log
  6. Settings        — strategy & regime-filter configuration

Run:
    streamlit run streamlit_goldmine_app.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streamlit as st

try:
    import MetaTrader5 as mt5
except Exception:  # MT5 optional until backtest/live is used
    mt5 = None

# -----------------------------------------------------------------------------
# Make the strategy + regime modules importable
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent          # regime_monitor/strategy/
GRANDPARENT = HERE.parent.parent  # regime_monitor/ (where regime_predictor.py lives)
for _p in (str(HERE), str(PARENT), str(GRANDPARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import goldmine_standalone as gm
except Exception as exc:  # pragma: no cover - import guard
    gm = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

# Add grandparent directory (regime_monitor/) to path for regime_predictor import
REGIME_PARENT = HERE.parent.parent
if str(REGIME_PARENT) not in sys.path:
    sys.path.insert(0, str(REGIME_PARENT))

try:
    from regime_predictor import RegimePredictor  # noqa: F401
except Exception as exc:
    RegimePredictor = None
    _REGIME_IMPORT_ERROR = exc
else:
    _REGIME_IMPORT_ERROR = None

# -----------------------------------------------------------------------------
# Page config & professional styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Goldmine • Regime-Filtered Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
:root {
  --gold: #f5a623;
  --gold-dim: #d48806;
  --up: #26a69a;
  --down: #ef5350;
  --range: #c3c2b7;
  --bg: #0f1115;
  --card: #1a1d24;
  --card-border: #2d323c;
  --text: #e8eaed;
  --muted: #9aa0a6;
}
body { background: var(--bg); color: var(--text); }
.stApp { background: var(--bg); }

/* Hide Streamlit chrome (NOT the sidebar) */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
.stApp > div:first-child {padding-top: 1rem;}

.metric-card {
  background: var(--card);
  border: 1px solid var(--card-border);
  border-radius: 10px;
  padding: 12px 16px;
  box-sizing: border-box;
}
.metric-card .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }
.metric-card .value { font-size: 1.5rem; font-weight: 700; margin: 0; }
.metric-card .delta { font-size: 0.82rem; margin-top: 3px; }
.delta.pos { color: var(--up); }
.delta.neg { color: var(--down); }
.delta.neu { color: var(--muted); }

.tab-header {
  background: var(--card);
  border: 1px solid var(--card-border);
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 1rem;
}
.tab-header h2 { margin: 0 0 4px 0; font-size: 1.25rem; color: var(--text); }
.tab-header p { margin: 0; color: var(--muted); font-size: 0.9rem; }

.regime-badge {
  display: inline-block; padding: 4px 10px; border-radius: 12px;
  font-size: 0.8rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
}
.regime-uptrend { background: #2a78d6; color: #fff; }
.regime-downtrend { background: #e34948; color: #fff; }
.regime-range { background: #c3c2b7; color: #111; }

.section {
  background: var(--card);
  border: 1px solid var(--card-border);
  border-radius: 10px;
  padding: 16px 20px;
  margin-bottom: 1rem;
}
.section h3 { margin: 0 0 10px 0; font-size: 1rem; color: var(--text); text-transform: uppercase; letter-spacing: 0.04em; }
.stDataFrame, .stTable { font-size: 0.86rem; }

.small-note { color: var(--muted); font-size: 0.82rem; margin-top: 6px; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MT5 terminal path auto-detection
# -----------------------------------------------------------------------------
COMMON_MT5_PATHS = [
    r"C:\Program Files\MetaTrader 5\terminal64.exe",
    r"C:\Program Files (x86)\MetaTrader 5\terminal64.exe",
    r"C:\Program Files\Exness MT5\terminal64.exe",
    r"C:\Program Files (x86)\Exness MT5\terminal64.exe",
    r"C:\Users\%USERNAME%\AppData\Roaming\MetaQuotes\Terminal\*\terminal64.exe",
]

def detect_mt5_terminal():
    """Auto-detect an installed MetaTrader 5 terminal64.exe path."""
    import glob as _glob
    for path in COMMON_MT5_PATHS:
        if "%USERNAME%" in path:
            path = path.replace("%USERNAME%", os.environ.get("USERNAME", ""))
        matches = _glob.glob(path) if "*" in path else [path]
        for m in matches:
            if os.path.exists(m):
                return m
    return None

AUTO_TERMINAL = detect_mt5_terminal()

# -----------------------------------------------------------------------------
# Persistent MT5 connection in session state
# -----------------------------------------------------------------------------
def mt5_connect(terminal_path=None):
    """Connect to MT5, store handle + symbol info in session state. Returns (ok, msg)."""
    if mt5 is None:
        return False, "MetaTrader5 package not installed"
    if st.session_state.get("gm_mt5_connected"):
        return True, "already connected"
    try:
        ok = mt5.initialize(terminal_path) if terminal_path else mt5.initialize()
    except Exception as e:
        return False, f"mt5.initialize raised: {e}"
    if not ok:
        return False, f"mt5.initialize failed: {mt5.last_error()}"
    acc = mt5.account_info()
    si = mt5.symbol_info("XAUUSDm")
    st.session_state.gm_mt5_connected = True
    st.session_state.gm_mt5_terminal = terminal_path or "auto"
    st.session_state.gm_mt5_account = acc.login if acc else None
    st.session_state.gm_mt5_server = acc.server if acc else None
    st.session_state.gm_mt5_balance = acc.balance if acc else None
    st.session_state.gm_mt5_symbol_visible = si.visible if si else None
    st.session_state.gm_mt5_point = si.point if si else None
    return True, "connected"


def mt5_disconnect():
    if mt5 is None:
        return
    try:
        mt5.shutdown()
    except Exception:
        pass
    st.session_state.gm_mt5_connected = False
    st.session_state.gm_mt5_terminal = None
    st.session_state.gm_mt5_account = None
    st.session_state.gm_mt5_server = None
    st.session_state.gm_mt5_balance = None
    st.session_state.gm_mt5_symbol_visible = None
    st.session_state.gm_mt5_point = None


def fetch_recent_m1(terminal_path=None, n=500):
    """Fetch latest M1 bars from connected terminal, return dict arrays like goldmine's to_data()."""
    if mt5 is None:
        return None
    if not st.session_state.get("gm_mt5_connected"):
        ok, _ = mt5_connect(terminal_path)
        if not ok:
            return None
    try:
        if not mt5.symbol_select("XAUUSDm", True):
            return None
        rates = mt5.copy_rates_from_pos("XAUUSDm", mt5.TIMEFRAME_M1, 0, n)
        if rates is None or len(rates) == 0:
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(columns={"tick_volume": "tickvol"})
        if "spread" not in df.columns:
            df["spread"] = np.nan
        return df[["time", "open", "high", "low", "close", "tickvol", "spread"]]
    except Exception:
        return None
def _init_state():
    defaults = {
        "gm_backtest_df": None,
        "gm_backtest_trades": None,
        "gm_run_id": 0,
        "gm_live_running": False,
        "gm_live_thread": None,
        "gm_live_log": [],
        "gm_positions": [],
        "gm_daily_pl": 0.0,
        "gm_current_regime": None,
        "gm_last_refresh": None,
        "gm_config": None,
        "gm_mt5_connected": False,
        "gm_mt5_terminal": None,
        "gm_mt5_account": None,
        "gm_mt5_server": None,
        "gm_mt5_balance": None,
        "gm_mt5_symbol_visible": None,
        "gm_mt5_point": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _regime_color(name: str) -> str:
    return {
        "UPTREND": "#2a78d6",
        "DOWNTREND": "#e34948",
        "RANGE": "#c3c2b7",
        "UPTREND_TO_RANGE": "#9ec5f4",
        "RANGE_TO_DOWNTREND": "#f4a9a8",
    }.get(name, "#9aa0a6")


def _fmt_currency(v: float) -> str:
    return f"${v:,.2f}"


def _fmt_pct(v: float) -> str:
    return f"{v:.1f}%"


def _load_m15_for_regime():
    """Load M15 CSV used for regime labels."""
    candidates = [
        Path("C:/Users/MYCkey98/Documents/Reversion/data/raw/XAUUSDm_M15_202401012300_202610302045.csv"),
        HERE.parent / "data" / "raw" / "XAUUSDm_M15_202401012300_202610302045.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _regime_at(ts, regime_df: pd.DataFrame):
    """Get regime at timestamp. Accepts both pd.Timestamp and Python datetime."""
    if regime_df is None or regime_df.empty:
        return "RANGE", 0.0
    # Convert to pd.Timestamp for searchsorted compatibility
    ts_pd = pd.Timestamp(ts)
    idx = regime_df.index
    pos = idx.searchsorted(ts_pd, side="right") - 1
    if pos < 0:
        pos = 0
    row = regime_df.iloc[pos]
    return row.get("regime_now_3class", "RANGE"), float(row.get("score", 0.0))


# -----------------------------------------------------------------------------
# Sidebar configuration
# -----------------------------------------------------------------------------
def sidebar_config():
    st.sidebar.title("⚙️ Goldmine Control")
    st.sidebar.caption("Regime-filtered reverse basket strategy")

    st.sidebar.markdown("### Strategy")
    symbol = st.sidebar.selectbox(
        "Symbol", ["XAUUSDm", "XAUUSD", "EURUSDm", "GBPUSDm"], index=0,
    )
    lot = st.sidebar.number_input("Lot per leg", 0.01, 10.0, 0.10, 0.01)
    legs = st.sidebar.number_input("Legs (basket size)", 1, 10, 3, 1)
    daily_target = st.sidebar.number_input("Daily target ($)", 0.0, 10000.0, 100.0, 10.0)
    daily_loss_limit = st.sidebar.number_input("Daily loss limit ($)", 0.0, 10000.0, 1000.0, 10.0)
    max_hours = st.sidebar.number_input("Max trade hours", 0.5, 24.0, 2.5, 0.5)

    st.sidebar.markdown("### Filters")
    use_regime_filter = st.sidebar.checkbox("Enable ML regime filter (skip RANGE)", value=True)
    atr_only = st.sidebar.checkbox("Use ATR regime filter only (no ML)", value=False)
    boost = st.sidebar.checkbox("Enable boost (x2 lot & target)", value=True)

    st.sidebar.markdown("### ATR Floor Filter")
    atr_floor = st.sidebar.number_input("ATR floor ($/oz, 0=disabled)", 0.0, 20.0, 4.0, 0.5)
    atr_floor_mode = st.sidebar.selectbox("Floor mode", ["dollar", "natr", "adaptive"], index=0)
    if atr_floor_mode == "adaptive":
        atr_floor_percentile = st.sidebar.number_input("Percentile", 5.0, 50.0, 20.0, 5.0)
        atr_floor_lookback = st.sidebar.number_input("Lookback (M15 bars)", 50, 500, 200, 50)
    else:
        atr_floor_percentile = 20.0
        atr_floor_lookback = 200

    st.sidebar.markdown("### ML Exit Model")
    ml_enabled = st.sidebar.checkbox("Enable ML exit model", value=False)
    ml_threshold = st.sidebar.slider("ML exit threshold", 0.1, 0.9, 0.3, 0.05)
    ml_max_losses = st.sidebar.number_input("Max consecutive ML losses/day", 1, 10, 3, 1)

    st.sidebar.markdown("### Risk")
    compound = st.sidebar.checkbox("Compounding sizing", value=False)
    balance = st.sidebar.number_input("Starting balance ($)", 100.0, 100000.0, 1000.0, 100.0)
    spread_k = st.sidebar.slider("Spread multiplier (stress test)", 0.5, 3.0, 1.0, 0.1)

    st.sidebar.markdown("### Backtest window")
    start_date = st.sidebar.date_input("From", datetime(2025, 1, 1))
    end_date = st.sidebar.date_input("To", datetime(2026, 10, 30))
    warmup = st.sidebar.number_input("Warmup days", 30, 180, 60, 10)

    st.sidebar.divider()
    st.sidebar.markdown("### MT5 terminal")
    st.sidebar.caption(f"Auto-detected: {AUTO_TERMINAL or 'none found'}")
    terminal_path = st.sidebar.text_input("terminal64.exe path (override)", value=AUTO_TERMINAL or "")

    col_cx, col_df = st.sidebar.columns(2)
    with col_cx:
        if st.button("Connect MT5", use_container_width=True):
            ok, msg = mt5_connect(terminal_path or None)
            if ok:
                st.sidebar.success(f"MT5 connected (acc {st.session_state.gm_mt5_account})")
            else:
                st.sidebar.error(f"Connect failed: {msg}")
    with col_df:
        if st.button("Disconnect", use_container_width=True):
            mt5_disconnect()
            st.sidebar.info("MT5 disconnected")

    st.sidebar.markdown("#### Connection status")
    if st.session_state.gm_mt5_connected:
        st.sidebar.markdown(
            f"<div class='metric-card'><div class='label'>MT5</div>"
            f"<div class='value'>✅ Connected</div>"
            f"<div class='small-note'>Acc {st.session_state.gm_mt5_account} · "
            f"{st.session_state.gm_mt5_server} · Balance ${st.session_state.gm_mt5_balance:,.2f}</div></div>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Symbol XAUUSDm visible: {st.session_state.gm_mt5_symbol_visible} · point {st.session_state.gm_mt5_point}")
    else:
        st.sidebar.markdown(
            "<div class='metric-card'><div class='label'>MT5</div>"
            "<div class='value'>❌ Not connected</div>"
            "<div class='small-note'>Click Connect MT5</div></div>",
            unsafe_allow_html=True,
        )

    st.sidebar.markdown("#### Live data fetch")
    fetch_n = st.sidebar.number_input("Bars to fetch", 100, 5000, 500, 100)
    if st.sidebar.button("Fetch latest M1 from terminal", use_container_width=True):
        df_new = fetch_recent_m1(terminal_path or None, int(fetch_n))
        if df_new is None:
            st.sidebar.error("Fetch failed — is MT5 running and XAUUSDm in Market Watch?")
        else:
            st.session_state.gm_fetched_df = df_new
            st.session_state.gm_fetch_time = datetime.now()
            st.sidebar.success(f"Fetched {len(df_new)} M1 bars")

    st.sidebar.divider()
    st.sidebar.caption("Built for Goldmine / MoneyMaker replica")
    return dict(
        symbol=symbol, lot=lot, legs=legs, daily_target=daily_target,
        daily_loss_limit=daily_loss_limit, max_hours=max_hours,
        use_regime_filter=use_regime_filter, atr_only=atr_only, boost=boost,
        compound=compound, balance=balance, spread_k=spread_k,
        start_date=start_date, end_date=end_date, warmup=warmup,
        terminal_path=terminal_path,
        # ATR Floor Filter
        atr_floor=atr_floor, atr_floor_mode=atr_floor_mode,
        atr_floor_percentile=atr_floor_percentile, atr_floor_lookback=atr_floor_lookback,
        # ML Exit Model
        ml_enabled=ml_enabled, ml_threshold=ml_threshold, ml_max_losses=ml_max_losses,
    )


cfg = sidebar_config()

# -----------------------------------------------------------------------------
# M1 Data loader (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading M1 history from cache...")
def _load_m1_data(cfg: dict):
    """Load M1 history using goldmine_standalone's loader. Returns dict with ts, tm, o, h, l, c, tv, sp."""
    if gm is None:
        return None
    config = gm.Config()
    config.symbol = cfg["symbol"]
    # ATR Floor Filter
    config.atr_floor = cfg.get("atr_floor", 4.0)
    config.atr_floor_mode = cfg.get("atr_floor_mode", "dollar")
    config.atr_floor_percentile = cfg.get("atr_floor_percentile", 20.0)
    config.atr_floor_lookback = cfg.get("atr_floor_lookback", 200)

    start = pd.Timestamp(cfg["start_date"]) - pd.Timedelta(days=cfg["warmup"])
    try:
        d = gm.load_history(
            config, start.to_pydatetime(),
            update=True, refresh=False, terminal=cfg["terminal_path"] or None,
        )
    except Exception:
        d = gm.load_history(
            config, start.to_pydatetime(),
            update=False, refresh=True, terminal=cfg["terminal_path"] or None,
        )
    return d


# -----------------------------------------------------------------------------
# Timeframe aggregation (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _aggregate_tf(m1_dict: dict, tf_minutes: int, start_idx: int, end_idx: int):
    """Aggregate M1 data to higher timeframe using goldmine's numba-accelerated agg().
    Returns sliced arrays: O, H, L, C, TV, T0 (bar start times in minutes), gidx (M1->TF mapping)."""
    if m1_dict is None:
        return None
    # gm.agg expects the full dict; we'll slice after aggregation to avoid re-aggregating
    agg_result = gm.agg(m1_dict, tf_minutes)
    # Slice to the requested window
    gidx = agg_result["gidx"]
    # Find which aggregated bars fall within [start_idx, end_idx) in M1 space
    # gidx maps each M1 bar to its TF bar index
    tf_start = int(gidx[start_idx]) if start_idx < len(gidx) else 0
    tf_end = int(gidx[min(end_idx, len(gidx) - 1)]) + 1 if end_idx > 0 else 0
    tf_end = min(tf_end, len(agg_result["O"]))

    return dict(
        O=agg_result["O"][tf_start:tf_end],
        H=agg_result["H"][tf_start:tf_end],
        L=agg_result["L"][tf_start:tf_end],
        C=agg_result["C"][tf_start:tf_end],
        TV=agg_result["TV"][tf_start:tf_end],
        T0=agg_result["T0"][tf_start:tf_end],  # bar start times in minutes since epoch
        gidx=agg_result["gidx"],
        tf_start=tf_start,
        tf_end=tf_end,
    )


# -----------------------------------------------------------------------------
# Regime dataframe (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _build_regime_df():
    if gm is None:
        return None
    path = _load_m15_for_regime()
    if path is None:
        return None
    try:
        import MetaTrader5 as mt5  # noqa
    except Exception:
        pass
    df15 = pd.read_csv(path, sep="\t")
    df15 = df15.rename(columns={
        "<OPEN>": "open", "<HIGH>": "high", "<LOW>": "low", "<CLOSE>": "close",
        "<TICKVOL>": "tickvol", "<SPREAD>": "spread",
    })
    df15["time"] = pd.to_datetime(df15["<DATE>"] + " " + df15["<TIME>"], format="%Y.%m.%d %H:%M:%S")
    df15 = df15.set_index("time").sort_index()[["open", "high", "low", "close", "tickvol", "spread"]]

    if RegimePredictor is None:
        return None
    # Use the model copied to Goldmine strategy's models/ folder
    model_path = HERE / "models" / "reversion_bundle.joblib"
    predictor = RegimePredictor(model_path=model_path)
    if not predictor.load_model():
        return None
    hist = predictor.predict_history(df15)
    if hist is None:
        return None
    return hist[["regime_now_3class", "state_name", "score"]]


regime_df = _build_regime_df()

# -----------------------------------------------------------------------------
# Backtest runner (uses the existing replica, then applies regime filter)
# -----------------------------------------------------------------------------
def run_backtest(cfg: dict):
    if gm is None:
        st.error(f"Strategy module failed to load: {_IMPORT_ERROR}")
        return

    config = gm.Config()
    config.symbol = cfg["symbol"]
    config.lot = cfg["lot"]
    config.legs = cfg["legs"]
    config.daily_target = cfg["daily_target"]
    config.daily_loss_limit = cfg["daily_loss_limit"]
    config.max_trade_hours = cfg["max_hours"]
    config.boost = cfg["boost"]
    config.compounding = cfg["compound"]
    config.balance = cfg["balance"]
    # ATR Floor Filter
    config.atr_floor = cfg.get("atr_floor", 4.0)
    config.atr_floor_mode = cfg.get("atr_floor_mode", "dollar")
    config.atr_floor_percentile = cfg.get("atr_floor_percentile", 20.0)
    config.atr_floor_lookback = cfg.get("atr_floor_lookback", 200)
    # ML Exit Model
    config.ml_enabled = cfg.get("ml_enabled", False)
    config.ml_threshold = cfg.get("ml_threshold", 0.30)
    config.ml_max_consecutive_losses = cfg.get("ml_max_losses", 3)

    start = pd.Timestamp(cfg["start_date"])
    end = pd.Timestamp(cfg["end_date"]) + pd.Timedelta(days=1)  # exclusive

    # Fetch M1 history from MT5 terminal (cached on disk in GMStandalone_M1_XAUUSDm.npz)
    with st.spinner("Fetching M1 history from terminal..."):
        try:
            d = gm.load_history(
                config, start.to_pydatetime(),
                update=True, refresh=False, terminal=cfg["terminal_path"] or None,
            )
        except Exception:
            d = gm.load_history(
                config, start.to_pydatetime(),
                update=False, refresh=True, terminal=cfg["terminal_path"] or None,
            )

    P = gm.make_params(config)
    I = gm.indicators(d, P)

    # Convert window bounds to bar indices (signals() expects bar index, not epoch)
    s_min = int(pd.Timestamp(start).value // 60e9)
    e_min = int(pd.Timestamp(end).value // 60e9)
    start_idx = int(np.searchsorted(d["tm"], s_min))
    S = gm.signals(d, I, P, config, start=start_idx)
    if S.empty:
        st.error("No signals in this window.")
        return
    T = gm.simulate(d, S, config, start=s_min, end=e_min,
                    balance=cfg["balance"], spread_k=cfg["spread_k"])

    # Enrich with regime labels
    T = T.sort_values("entry").reset_index(drop=True)
    regimes = []
    scores = []
    for et in T.entry:
        r, s = _regime_at(et, regime_df)
        regimes.append(r)
        scores.append(s)
    T["regime_at_entry"] = regimes
    T["score_at_entry"] = scores
    T["win"] = T.pl > 0

    # Filtered view
    if cfg["use_regime_filter"]:
        F = T[T.regime_at_entry != "RANGE"].copy()
    else:
        F = T.copy()

    st.session_state.gm_backtest_df = T
    st.session_state.gm_backtest_trades = F
    st.session_state.gm_backtest_signals = S  # Save signals for filter verdicts in Trade Explore
    st.session_state.gm_run_id += 1
    st.success(f"Backtest complete: {len(T)} signals → {len(F)} trades after regime filter")


# -----------------------------------------------------------------------------
# Chart builders
# -----------------------------------------------------------------------------
def equity_curve(fig_df: pd.DataFrame, starting_balance: float):
    if fig_df.empty:
        return None
    eq = starting_balance + fig_df.pl.cumsum()
    roll_max = eq.cummax()
    dd = eq - roll_max
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, row_heights=[0.55, 0.2, 0.25],
                        subplot_titles=("Equity Curve", "Drawdown ($)", "Cumulative P/L"))
    fig.add_trace(go.Scatter(x=fig_df.exit, y=eq, name="Equity",
                             line=dict(color="#f5a623", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=fig_df.exit, y=roll_max, name="Peak",
                             line=dict(color="#9aa0a6", width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=fig_df.exit, y=dd, name="Drawdown",
                             fill="tozeroy", line=dict(color="#ef5350")), row=2, col=1)
    fig.add_trace(go.Bar(x=fig_df.exit, y=fig_df.pl.cumsum(), name="Cum P/L",
                         marker_color=np.where(fig_df.pl.cumsum() >= 0, "#26a69a", "#ef5350")), row=3, col=1)
    fig.update_layout(height=620, showlegend=False, hovermode="x unified",
                      plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                      font=dict(color="#e8eaed"), margin=dict(t=60, b=40, l=40, r=20))
    return fig


def _get_m1_bar_at(m1_data: dict, timestamp: pd.Timestamp) -> dict | None:
    """Get M1 candle data (o, h, l, c) at or nearest to given timestamp."""
    if m1_data is None:
        return None
    tm_arr = m1_data["tm"]  # minutes since epoch
    target_tm = int(timestamp.value // 60e9)
    idx = int(np.searchsorted(tm_arr, target_tm))
    if idx >= len(tm_arr):
        idx = len(tm_arr) - 1
    if idx < 0:
        idx = 0
    return {
        "o": float(m1_data["o"][idx]),
        "h": float(m1_data["h"][idx]),
        "l": float(m1_data["l"][idx]),
        "c": float(m1_data["c"][idx]),
        "tm": int(tm_arr[idx]),
    }


def price_chart_with_regime(trades: pd.DataFrame, m1_data: dict | None = None):
    """Show recent trades on a price chart with MT5-style arrows at candle low/high and diagonal connectors."""
    if trades.empty:
        return None

    fig = go.Figure()

    # If we have M1 data, use it for a baseline price line (close prices)
    if m1_data is not None and len(m1_data.get("ts", [])) > 0:
        ts_ms = (pd.to_datetime(m1_data["ts"]).astype("int64") // 1_000_000).to_numpy()
        fig.add_trace(go.Scatter(
            x=ts_ms, y=m1_data["c"],
            mode="lines", line=dict(color="#9aa0a6", width=0.8, dash="dot"),
            name="M1 Close", showlegend=False, hoverinfo="skip",
        ))

    for idx, t in trades.iterrows():
        is_long = t.dir == 1
        entry_px = t.entry_px
        exit_px = t.entry_px + t.pl / t.oz if t.oz else t.entry_px
        pl_color = "#26a69a" if t.pl >= 0 else "#ef5350"

        # Get M1 candle at entry/exit for precise arrow positioning
        entry_bar = _get_m1_bar_at(m1_data, t.entry) if m1_data else None
        exit_bar = _get_m1_bar_at(m1_data, t.exit) if m1_data else None

        # Arrow positions: Buy entry at candle LOW, Sell entry at candle HIGH
        # Exit arrows: opposite (Buy exit at HIGH, Sell exit at LOW)
        if entry_bar:
            entry_arrow_y = entry_bar["l"] if is_long else entry_bar["h"]
            entry_time_ms = int(entry_bar["tm"]) * 60 * 1000
        else:
            entry_arrow_y = entry_px * (0.9995 if is_long else 1.0005)
            entry_time_ms = int(t.entry.value // 1e6)

        if exit_bar:
            exit_arrow_y = exit_bar["h"] if is_long else exit_bar["l"]
            exit_time_ms = int(exit_bar["tm"]) * 60 * 1000
        else:
            exit_arrow_y = exit_px * (1.0005 if is_long else 0.9995)
            exit_time_ms = int(t.exit.value // 1e6)

        # Entry arrow (MT5 style: up for buy, down for sell, with white outline)
        entry_symbol = "triangle-up" if is_long else "triangle-down"
        entry_color = "#26a69a" if is_long else "#ef5350"
        fig.add_trace(go.Scatter(
            x=[entry_time_ms], y=[entry_arrow_y],
            mode="markers",
            marker=dict(symbol=entry_symbol, size=12, color=entry_color,
                       line=dict(width=1.5, color="white")),
            name=f"Entry #{idx}",
            showlegend=False,
            hovertemplate=(
                f"Position ID: {idx}<br>"
                f"Symbol: XAUUSDm<br>"
                f"Type: {'Buy' if is_long else 'Sell'}<br>"
                f"Volume: {t.lot:.2f} lots<br>"
                f"Open Time: {t.entry.strftime('%Y-%m-%d %H:%M:%S')}<br>"
                f"Open Price: {entry_px:.5f}<br>"
                f"Arrow at: {entry_arrow_y:.5f} (candle {'low' if is_long else 'high'})<br>"
                f"Regime: {t.get('regime_at_entry', 'N/A')}<extra></extra>"
            ),
        ))

        # Exit arrow (opposite direction)
        exit_symbol = "triangle-down" if is_long else "triangle-up"
        exit_color = "#ef5350" if is_long else "#26a69a"
        fig.add_trace(go.Scatter(
            x=[exit_time_ms], y=[exit_arrow_y],
            mode="markers",
            marker=dict(symbol=exit_symbol, size=12, color=exit_color,
                       line=dict(width=1.5, color="white")),
            name=f"Exit #{idx}",
            showlegend=False,
            hovertemplate=(
                f"Position ID: {idx}<br>"
                f"Symbol: XAUUSDm<br>"
                f"Type: {'Sell' if is_long else 'Buy'} (close)<br>"
                f"Volume: {t.lot:.2f} lots<br>"
                f"Close Time: {t.exit.strftime('%Y-%m-%d %H:%M:%S')}<br>"
                f"Close Price: {exit_px:.5f}<br>"
                f"Arrow at: {exit_arrow_y:.5f} (candle {'high' if is_long else 'low'})<br>"
                f"P/L: ${t.pl:+.2f}<br>"
                f"MAE: ${t.get('mae', 0):.2f}<br>"
                f"MFE: ${t.get('mfe', 0):.2f}<br>"
                f"Duration: {int(t.get('dur_min', 0))} min<br>"
                f"Regime: {t.get('regime_at_entry', 'N/A')}<extra></extra>"
            ),
        ))

        # Diagonal dotted line connecting entry to exit (trade link)
        fig.add_trace(go.Scatter(
            x=[entry_time_ms, exit_time_ms], y=[entry_arrow_y, exit_arrow_y],
            mode="lines",
            line=dict(color="#2a78d6", width=1.5, dash="dot"),
            name=f"Trade #{idx} Link",
            showlegend=False,
            hoverinfo="skip",
        ))

        # Price labels at entry and exit
        fig.add_annotation(
            x=entry_time_ms, y=entry_px,
            text=f"  {entry_px:.5f}", showarrow=False,
            font=dict(color=entry_color, size=10, family="monospace"),
            xanchor="left", yanchor="middle",
            bgcolor="rgba(26,29,36,0.85)", bordercolor=entry_color, borderwidth=1,
        )
        fig.add_annotation(
            x=exit_time_ms, y=exit_px,
            text=f"  {exit_px:.5f} (${t.pl:+.2f})", showarrow=False,
            font=dict(color=pl_color, size=10, family="monospace"),
            xanchor="left", yanchor="middle",
            bgcolor="rgba(26,29,36,0.85)", bordercolor=pl_color, borderwidth=1,
        )

    fig.update_layout(
        height=420, plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
        font=dict(color="#e8eaed"), margin=dict(t=20, b=40, l=40, r=20),
        xaxis_title="Time", yaxis_title="Price",
        hovermode="x unified",
    )
    return fig


def regime_correlation_charts(trades: pd.DataFrame, filtered: pd.DataFrame):
    if trades.empty:
        return None, None
    g = trades.groupby("regime_at_entry").agg(
        trades=("pl", "size"), wins=("win", "sum"), net=("pl", "sum"), avg=("pl", "mean"),
    ).reset_index()
    g["winrate"] = g.wins / g.trades * 100

    fig1 = go.Figure()
    colors = {"UPTREND": "#2a78d6", "DOWNTREND": "#e34948", "RANGE": "#c3c2b7"}
    fig1.add_trace(go.Bar(x=g.regime_at_entry, y=g.winrate,
                          marker_color=[colors.get(x, "#9aa0a6") for x in g.regime_at_entry],
                          text=[f"{v:.1f}%" for v in g.winrate], textposition="auto"))
    fig1.update_layout(title="Win Rate by Regime", yaxis_title="Win rate (%)",
                       plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                       font=dict(color="#e8eaed"), height=360)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=g.regime_at_entry, y=g.net,
                          marker_color=[colors.get(x, "#9aa0a6") for x in g.regime_at_entry],
                          text=[f"${v:,.0f}" for v in g.net], textposition="auto"))
    fig2.update_layout(title="Net P/L by Regime", yaxis_title="Net P/L ($)",
                       plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                       font=dict(color="#e8eaed"), height=360)

    # Regime x direction heatmap
    gd = trades.groupby(["regime_at_entry", "dir"]).agg(
        wr=("win", "mean"), n=("pl", "size"),
    ).reset_index()
    pivot = gd.pivot(index="regime_at_entry", columns="dir", values="wr").fillna(0) * 100
    fig3 = go.Figure(data=go.Heatmap(
        z=pivot.values, x=["SELL (-1)" if -1 in pivot.columns else "", "BUY (1)" if 1 in pivot.columns else ""],
        y=pivot.index, colorscale="RdYlGn", zmin=0, zmax=100,
        text=[[f"{v:.0f}%" for v in row] for row in pivot.values], texttemplate="%{text}",
    ))
    fig3.update_layout(title="Win Rate: Regime × Direction",
                       plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                       font=dict(color="#e8eaed"), height=300)

    return fig1, fig2, fig3


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_overview, tab_backtest, tab_regime, tab_chart, tab_explore, tab_live, tab_settings = st.tabs([
    "📊 Overview", "🧪 Backtest", "📈 Regime Analysis", "📉 Chart Analysis",
    "🔍 Trade Explore", "🔴 Live Trading", "🛠 Settings",
])

# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================
with tab_overview:
    st.markdown('<div class="tab-header"><h2>📊 Strategy Overview</h2>'
                '<p>Goldmine reverse-basket EA replica with ML regime filter. '
                'Skip RANGE regime trades to preserve edge.</p></div>', unsafe_allow_html=True)

    T = st.session_state.gm_backtest_trades
    allT = st.session_state.gm_backtest_df

    c1, c2, c3, c4, c5 = st.columns(5)
    if allT is not None and not allT.empty:
        net = allT.pl.sum(); wr = (allT.pl > 0).mean() * 100
        with c1:
            st.markdown('<div class="metric-card"><div class="label">Total Trades</div>'
                        f'<div class="value">{len(allT)}</div>'
                        '<div class="delta neu">All signals</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-card"><div class="label">Net P/L</div>'
                        f'<div class="value">{_fmt_currency(net)}</div>'
                        f'<div class="delta {"pos" if net>=0 else "neg"}">{"+" if net>=0 else ""}{net:,.0f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="metric-card"><div class="label">Win Rate</div>'
                        f'<div class="value">{wr:.1f}%</div>'
                        '<div class="delta neu">All regimes</div></div>', unsafe_allow_html=True)
        with c4:
            f_net = F.pl.sum() if (F := st.session_state.gm_backtest_trades) is not None else 0
            st.markdown('<div class="metric-card"><div class="label">Filtered Net (no RANGE)</div>'
                        f'<div class="value">{_fmt_currency(f_net)}</div>'
                        '<div class="delta neu">RANGE skipped</div></div>', unsafe_allow_html=True)
        with c5:
            f_wr = (F.pl > 0).mean() * 100 if (F := st.session_state.gm_backtest_trades) is not None else 0
            st.markdown('<div class="metric-card"><div class="label">Filtered Win Rate</div>'
                        f'<div class="value">{f_wr:.1f}%</div>'
                        '<div class="delta pos">vs 77.4% base</div></div>', unsafe_allow_html=True)
    else:
        for col in [c1, c2, c3, c4, c5]:
            col.markdown('<div class="metric-card"><div class="label">—</div>'
                         '<div class="value">--</div><div class="small-note">Run a backtest</div></div>', unsafe_allow_html=True)

    st.markdown("### Current Market Regime (ML)")
    if regime_df is not None and not regime_df.empty:
        last = regime_df.iloc[-1]
        rname = last["regime_now_3class"]; score = last["score"]
        badge_cls = {"UPTREND": "regime-uptrend", "DOWNTREND": "regime-downtrend", "RANGE": "regime-range"}.get(rname, "")
        st.markdown(f'<span class="regime-badge {badge_cls}">{rname}</span> '
                    f'<span class="small-note">· trend score {score:+.3f} · last bar {regime_df.index[-1]}</span>',
                    unsafe_allow_html=True)
        action = ("✅ Trade aligned with regime" if rname != "RANGE" else "⛔ RANGE — regime filter would SKIP new entries")
        st.info(action)
    else:
        st.warning("Regime model data not available. Run backtest or place reversion_bundle.joblib in models/.")

    st.markdown("### Recent Trades")
    if st.session_state.gm_backtest_trades is not None and not st.session_state.gm_backtest_trades.empty:
        show = st.session_state.gm_backtest_trades.tail(10)[
            ["entry", "dir", "regime_at_entry", "reason", "pl", "balance"]
        ].copy()
        show["dir"] = show["dir"].map({1: "BUY", -1: "SELL"})
        show["pl"] = show["pl"].map(lambda v: f"${v:,.2f}")
        show.columns = ["Time", "Dir", "Regime", "Exit", "P/L", "Balance"]
        st.dataframe(show, use_container_width=True, hide_index=True)
    else:
        st.caption("No backtest results yet. Go to the Backtest tab.")

# =============================================================================
# TAB 2: BACKTEST
# =============================================================================
with tab_backtest:
    st.markdown('<div class="tab-header"><h2>🧪 Historical Backtest</h2>'
                '<p>Replay the Goldmine replica on cached M1 history and apply the ML regime filter.</p></div>',
                unsafe_allow_html=True)

    col_run, col_info = st.columns([1, 3])
    with col_run:
        if st.button("🚀 Run Backtest", type="primary", use_container_width=True):
            run_backtest(cfg)
    with col_info:
        st.caption("Data: M1 history from MT5 terminal (cached as GMStandalone_M1_XAUUSDm.npz)")

    T = st.session_state.gm_backtest_df
    F = st.session_state.gm_backtest_trades

    if T is not None and not T.empty:
        st.markdown("### Results Summary")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(f'<div class="metric-card"><div class="label">Trades (filtered)</div>'
                        f'<div class="value">{len(F)}</div><div class="small-note">of {len(T)} total</div></div>', unsafe_allow_html=True)
        with r2:
            st.markdown(f'<div class="metric-card"><div class="label">Net P/L</div>'
                        f'<div class="value">{_fmt_currency(F.pl.sum())}</div></div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f'<div class="metric-card"><div class="label">Win Rate</div>'
                        f'<div class="value">{(F.pl>0).mean()*100:.1f}%</div></div>', unsafe_allow_html=True)
        with r4:
            st.markdown(f'<div class="metric-card"><div class="label">Avg / Trade</div>'
                        f'<div class="value">{_fmt_currency(F.pl.mean())}</div></div>', unsafe_allow_html=True)

        st.markdown("### Equity Curve")
        fig_eq = equity_curve(F, cfg["balance"])
        if fig_eq:
            st.plotly_chart(fig_eq, use_container_width=True)

        st.markdown("### Trade Log (filtered, RANGE skipped)")
        disp = F[["entry", "dir", "regime_at_entry", "boost", "reason", "pl", "mae", "mfe", "dur_min", "balance"]].copy()
        disp["dir"] = disp["dir"].map({1: "LONG", -1: "SHORT"})
        disp["entry"] = disp["entry"].dt.strftime("%Y-%m-%d %H:%M")
        disp.columns = ["Time", "Dir", "Regime", "Boost", "Exit", "P/L", "MAE", "MFE", "Dur (m)", "Balance"]
        disp["P/L"] = disp["P/L"].map(lambda v: f"{v:+.2f}")
        st.dataframe(disp, use_container_width=True, hide_index=True, height=360)

        csv = F.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download filtered trades CSV", data=csv,
                           file_name=f"goldmine_backtest_filtered_{cfg['start_date']}_{cfg['end_date']}.csv",
                           mime="text/csv", use_container_width=True)

# =============================================================================
# TAB 3: REGIME ANALYSIS
# =============================================================================
with tab_regime:
    st.markdown('<div class="tab-header"><h2>📈 Regime Correlation Analysis</h2>'
                '<p>Which market regime drives Goldmine wins — and which causes losses. '
                'Validates the decision to skip RANGE.</p></div>', unsafe_allow_html=True)

    T = st.session_state.gm_backtest_df
    if T is None or T.empty:
        st.info("Run a backtest first to populate regime analysis.")
    else:
        fig_wr, fig_net, fig_heat = regime_correlation_charts(T, st.session_state.gm_backtest_trades)
        c1, c2 = st.columns(2)
        with c1:
            if fig_wr: st.plotly_chart(fig_wr, use_container_width=True)
        with c2:
            if fig_net: st.plotly_chart(fig_net, use_container_width=True)
        if fig_heat: st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown("### Regime × Direction Table")
        gd = T.groupby(["regime_at_entry", "dir"]).agg(
            trades=("pl", "size"),
            wins=("win", "sum"),
            net=("pl", "sum"),
            avg=("pl", "mean"),
        ).reset_index()
        gd["winrate"] = gd.wins / gd.trades * 100
        gd["dir"] = gd["dir"].map({1: "LONG", -1: "SHORT"})
        gd = gd.pivot(index="regime_at_entry", columns="dir", values=["trades", "winrate", "net", "avg"])
        st.dataframe(gd.round(2), use_container_width=True)

        st.markdown("### Filter Impact: Original vs No-RANGE")
        F = st.session_state.gm_backtest_trades
        comp = pd.DataFrame([
            {"Scenario": "Original (all regimes)", "Trades": len(T), "Net P/L": T.pl.sum(),
             "Win Rate": (T.pl > 0).mean() * 100, "Avg/Trade": T.pl.mean(),
             "Loss-Limit Exits": int((T.reason == "loss limit").sum())},
            {"Scenario": "Filtered (skip RANGE)", "Trades": len(F), "Net P/L": F.pl.sum(),
             "Win Rate": (F.pl > 0).mean() * 100, "Avg/Trade": F.pl.mean(),
             "Loss-Limit Exits": int((F.reason == "loss limit").sum())},
        ])
        st.dataframe(comp.style.format({
            "Net P/L": "${:,.0f}", "Win Rate": "{:.1f}%", "Avg/Trade": "${:,.2f}",
        }), use_container_width=True, hide_index=True)

        kept = F.pl.sum() / T.pl.sum() * 100
        st.success(f"Skipping RANGE keeps {kept:.0f}% of net profit on {100*len(F)/len(T):.0f}% of trades — "
                   f"removing {len(T)-len(F)} low-edge trades.")

# =============================================================================
# TAB 4: CHART ANALYSIS
# =============================================================================
with tab_chart:
    st.markdown('<div class="tab-header"><h2>📉 Chart Analysis</h2>'
                '<p>Price action with regime background shading and MT5-style trade entry/exit arrows.</p></div>',
                unsafe_allow_html=True)

    T = st.session_state.gm_backtest_trades
    if T is None or T.empty:
        st.info("Run a backtest first to populate chart analysis.")
    else:
        n = st.slider("Last N trades to show", 10, min(200, len(T)), min(50, len(T)))
        recent = T.tail(n)

        # Load M1 data for precise arrow positioning at candle low/high
        m1_data = _load_m1_data(cfg)

        fig_chart = price_chart_with_regime(recent, m1_data)
        if fig_chart:
            st.plotly_chart(fig_chart, use_container_width=True)

        st.markdown("### P/L Distribution by Regime")
        import plotly.express as px
        fig_box = px.box(T, x="regime_at_entry", y="pl", color="regime_at_entry",
                         color_discrete_map={"UPTREND": "#2a78d6", "DOWNTREND": "#e34948", "RANGE": "#c3c2b7"},
                     title="P/L per Trade by Regime")
        fig_box.update_layout(plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                              font=dict(color="#e8eaed"), height=400)
        st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("### Hold Duration vs Regime")
        fig_dur = px.box(T, x="regime_at_entry", y="dur_min", color="regime_at_entry",
                         color_discrete_map={"UPTREND": "#2a78d6", "DOWNTREND": "#e34948", "RANGE": "#c3c2b7"},
                     title="Trade Duration (minutes) by Regime")
        fig_dur.update_layout(plot_bgcolor="#1a1d24", paper_bgcolor="#1a1d24",
                              font=dict(color="#e8eaed"), height=400)
        st.plotly_chart(fig_dur, use_container_width=True)

# =============================================================================
# TAB 5: TRADE EXPLORE
# =============================================================================
with tab_explore:
    st.markdown('<div class="tab-header"><h2>🔍 Trade Explore</h2>'
                '<p>Inspect individual trades bar-by-bar with configurable lookback/lookforward and multi-timeframe views.</p></div>',
                unsafe_allow_html=True)

    F = st.session_state.gm_backtest_trades
    if F is None or F.empty:
        st.info("Run a backtest first to populate trade exploration.")
    else:
        # Load M1 data
        m1_data = _load_m1_data(cfg)

        if m1_data is None:
            st.error("Failed to load M1 data. Check MT5 connection and cache.")
        else:
            # Trade selector
            trade_options = []
            for idx, row in F.iterrows():
                dir_str = "LONG" if row["dir"] == 1 else "SHORT"
                regime = row.get("regime_at_entry", "N/A")
                pl_str = f"${row['pl']:+.2f}"
                label = f"Trade #{idx} | {row['entry'].strftime('%Y-%m-%d %H:%M')} | {dir_str} | {regime} | {pl_str}"
                trade_options.append((label, idx))

            selected_label, selected_idx = st.selectbox(
                "Select Trade",
                options=trade_options,
                format_func=lambda x: x[0],
                index=len(trade_options) - 1,  # default to most recent
            )

            trade = F.loc[selected_idx]

            # Timeframe controls
            col_tf1, col_tf2, col_tf3, col_tf4 = st.columns(4)
            with col_tf1:
                base_tf = st.selectbox(
                    "Base Timeframe",
                    options=[1, 3, 5, 15, 60],
                    format_func=lambda x: f"M{x}" if x < 60 else "H1",
                    index=0,  # M1 default
                )
            with col_tf2:
                lookback = st.number_input("Lookback bars", 10, 200, 30, 5)
            with col_tf3:
                lookforward = st.number_input("Lookforward bars", 10, 200, 30, 5)
            with col_tf4:
                context_tf = st.selectbox(
                    "Context Timeframe (overlay)",
                    options=[None, 3, 5, 15, 60],
                    format_func=lambda x: "None" if x is None else (f"M{x}" if x < 60 else "H1"),
                    index=0,
                )

            # Find M1 indices for entry and exit
            entry_tm = int(trade["entry"].value // 60e9)  # minutes since epoch
            exit_tm = int(trade["exit"].value // 60e9)

            # Find M1 bar indices
            tm_arr = m1_data["tm"]
            entry_idx = int(np.searchsorted(tm_arr, entry_tm))
            exit_idx = int(np.searchsorted(tm_arr, exit_tm))

            # Calculate window in M1 bars
            m1_per_base = base_tf
            start_idx = max(0, entry_idx - lookback * m1_per_base)
            end_idx = min(len(tm_arr), exit_idx + lookforward * m1_per_base + 1)

            # Aggregate base timeframe
            with st.spinner(f"Aggregating {base_tf}min bars..."):
                base_agg = _aggregate_tf(m1_data, base_tf, start_idx, end_idx)

            if base_agg is None or len(base_agg["O"]) == 0:
                st.error("No data in selected window.")
            else:
                # Convert T0 (minutes since epoch) to numeric timestamps (ms since epoch)
                # Plotly 5.24.1 with pandas 2.3.3: use numeric to avoid Timestamp/datetime arithmetic issues in internal _mean
                base_times_ms = (pd.to_datetime(base_agg["T0"], unit="m").astype("int64") // 1_000_000).to_numpy()

                # Determine which base bar contains entry/exit
                base_gidx = base_agg["gidx"]
                entry_base_idx = int(base_gidx[entry_idx]) - base_agg["tf_start"] if entry_idx < len(base_gidx) else 0
                exit_base_idx = int(base_gidx[exit_idx]) - base_agg["tf_start"] if exit_idx < len(base_gidx) else len(base_agg["O"]) - 1
                entry_base_idx = max(0, min(entry_base_idx, len(base_agg["O"]) - 1))
                exit_base_idx = max(0, min(exit_base_idx, len(base_agg["O"]) - 1))

                # Build main candlestick chart
                fig = go.Figure()

                # Base timeframe candles
                colors = np.where(base_agg["C"] >= base_agg["O"], "#26a69a", "#ef5350")
                fig.add_trace(go.Candlestick(
                    x=base_times_ms,
                    open=base_agg["O"],
                    high=base_agg["H"],
                    low=base_agg["L"],
                    close=base_agg["C"],
                    name=f"{'M' if base_tf < 60 else 'H'}{base_tf if base_tf < 60 else 1}",
                    increasing_line_color="#26a69a",
                    decreasing_line_color="#ef5350",
                    increasing_fillcolor="#26a69a",
                    decreasing_fillcolor="#ef5350",
                    whiskerwidth=0.8,
                ))

                # MT5-style order visualization (using M1 candle low/high for precise arrow positioning)
                is_long = trade["dir"] == 1
                entry_px = trade["entry_px"]
                exit_px = trade["entry_px"] + trade["pl"] / trade["oz"] if trade["oz"] else trade["entry_px"]

                # Get exact M1 candle at entry/exit times for MT5-style arrow positioning
                entry_bar = _get_m1_bar_at(m1_data, trade["entry"]) if m1_data else None
                exit_bar = _get_m1_bar_at(m1_data, trade["exit"]) if m1_data else None

                # Arrow positions: Buy entry at candle LOW, Sell entry at candle HIGH
                # Exit: Buy exit at HIGH, Sell exit at LOW (opposite of entry)
                if entry_bar:
                    entry_arrow_y = entry_bar["l"] if is_long else entry_bar["h"]
                    entry_time_ms = int(entry_bar["tm"]) * 60 * 1000
                else:
                    entry_time_ms = base_times_ms[entry_base_idx] if 0 <= entry_base_idx < len(base_times_ms) else None
                    entry_arrow_y = entry_px * (0.9995 if is_long else 1.0005)

                if exit_bar:
                    exit_arrow_y = exit_bar["h"] if is_long else exit_bar["l"]
                    exit_time_ms = int(exit_bar["tm"]) * 60 * 1000
                else:
                    exit_time_ms = base_times_ms[exit_base_idx] if 0 <= exit_base_idx < len(base_times_ms) else None
                    exit_arrow_y = exit_px * (1.0005 if is_long else 0.9995)

                # Dotted diagonal line connecting entry arrow to exit arrow (trade link)
                if entry_time_ms is not None and exit_time_ms is not None:
                    fig.add_trace(go.Scatter(
                        x=[entry_time_ms, exit_time_ms],
                        y=[entry_arrow_y, exit_arrow_y],
                        mode="lines",
                        line=dict(color="#2a78d6", width=1.5, dash="dot"),
                        name="Trade Link",
                        showlegend=False,
                        hoverinfo="skip",
                    ))

                # Entry arrow marker (MT5 style: up arrow for long at candle low, down for short at candle high)
                if entry_time_ms is not None:
                    arrow_symbol = "triangle-up" if is_long else "triangle-down"
                    arrow_color = "#26a69a" if is_long else "#ef5350"
                    fig.add_trace(go.Scatter(
                        x=[entry_time_ms],
                        y=[entry_arrow_y],
                        mode="markers",
                        marker=dict(symbol=arrow_symbol, size=14, color=arrow_color, line=dict(width=1.5, color="white")),
                        name="Entry",
                        showlegend=False,
                        hovertemplate=(
                            f"Position ID: {selected_idx}<br>"
                            f"Symbol: XAUUSDm<br>"
                            f"Type: {'Buy' if is_long else 'Sell'}<br>"
                            f"Volume: {trade['lot']:.2f} lots<br>"
                            f"Open Time: {trade['entry'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
                            f"Open Price: {entry_px:.5f}<br>"
                            f"Arrow at: {entry_arrow_y:.5f} (candle {'low' if is_long else 'high'})<br>"
                            f"Regime: {trade.get('regime_at_entry', 'N/A')}<extra></extra>"
                        ),
                    ))
                    # Entry price label
                    fig.add_annotation(
                        x=entry_time_ms,
                        y=entry_px,
                        text=f"  {entry_px:.5f}",
                        showarrow=False,
                        font=dict(color=arrow_color, size=11, family="monospace"),
                        xanchor="left",
                        yanchor="middle",
                        bgcolor="rgba(26,29,36,0.8)",
                        bordercolor=arrow_color,
                        borderwidth=1,
                    )

                # Exit arrow marker (MT5 style: down arrow for long exit at candle high, up for short exit at candle low)
                if exit_time_ms is not None:
                    arrow_symbol = "triangle-down" if is_long else "triangle-up"
                    arrow_color = "#ef5350" if is_long else "#26a69a"
                    fig.add_trace(go.Scatter(
                        x=[exit_time_ms],
                        y=[exit_arrow_y],
                        mode="markers",
                        marker=dict(symbol=arrow_symbol, size=14, color=arrow_color, line=dict(width=1.5, color="white")),
                        name="Exit",
                        showlegend=False,
                        hovertemplate=(
                            f"Position ID: {selected_idx}<br>"
                            f"Symbol: XAUUSDm<br>"
                            f"Type: {'Sell' if is_long else 'Buy'} (close)<br>"
                            f"Volume: {trade['lot']:.2f} lots<br>"
                            f"Close Time: {trade['exit'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
                            f"Close Price: {exit_px:.5f}<br>"
                            f"Arrow at: {exit_arrow_y:.5f} (candle {'high' if is_long else 'low'})<br>"
                            f"P/L: ${trade['pl']:+.2f}<br>"
                            f"MAE: ${trade.get('mae', 0):.2f}<br>"
                            f"MFE: ${trade.get('mfe', 0):.2f}<br>"
                            f"Duration: {int(trade.get('dur_min', 0))} min<br>"
                            f"Regime: {trade.get('regime_at_entry', 'N/A')}<extra></extra>"
                        ),
                    ))
                    # Exit price label with P/L
                    pl_color = "#26a69a" if trade["pl"] >= 0 else "#ef5350"
                    fig.add_annotation(
                        x=exit_time_ms,
                        y=exit_px,
                        text=f"  {exit_px:.5f}  (${trade['pl']:+.2f})",
                        showarrow=False,
                        font=dict(color=pl_color, size=11, family="monospace"),
                        xanchor="left",
                        yanchor="middle",
                        bgcolor="rgba(26,29,36,0.8)",
                        bordercolor=pl_color,
                        borderwidth=1,
                    )

                # Vertical dashed lines at entry/exit times (subtle)
                if entry_time_ms is not None:
                    fig.add_vline(
                        x=entry_time_ms,
                        line=dict(color=("#26a69a" if is_long else "#ef5350"), width=1, dash="dash"),
                        opacity=0.4,
                    )
                if exit_time_ms is not None:
                    fig.add_vline(
                        x=exit_time_ms,
                        line=dict(color="#9aa0a6", width=1, dash="dash"),
                        opacity=0.4,
                    )

                # Context timeframe overlay
                if context_tf is not None:
                    with st.spinner(f"Loading {context_tf}min context..."):
                        ctx_agg = _aggregate_tf(m1_data, context_tf, start_idx, end_idx)

                    if ctx_agg is not None and len(ctx_agg["O"]) > 0:
                        ctx_times_ms = (pd.to_datetime(ctx_agg["T0"], unit="m").astype("int64") // 1_000_000).to_numpy()
                        # Add context close line on secondary y-axis
                        fig.add_trace(go.Scatter(
                            x=ctx_times_ms,
                            y=ctx_agg["C"],
                            mode="lines",
                            line=dict(color="#f5a623", width=1.5, dash="dot"),
                            name=f"{'M' if context_tf < 60 else 'H'}{context_tf if context_tf < 60 else 1} Close",
                            yaxis="y2",
                            opacity=0.7,
                        ))
                        # Update layout for secondary y-axis
                        fig.update_layout(
                            yaxis2=dict(
                                overlaying="y",
                                side="right",
                                showgrid=False,
                                title=f"{'M' if context_tf < 60 else 'H'}{context_tf if context_tf < 60 else 1} Close",
                                color="#f5a623",
                            )
                        )

                # Regime background shading if available
                if regime_df is not None and not regime_df.empty:
                    # Add regime-colored rectangles for each base bar
                    # Use numeric timestamps with ms offset for half timeframe
                    half_tf_ms = int(base_tf * 60 * 1000 / 2)  # half timeframe in milliseconds
                    for i, t_ms in enumerate(base_times_ms):
                        # Convert numeric timestamp to pd.Timestamp for regime lookup
                        t_pd = pd.Timestamp(t_ms, unit="ms")
                        r, _ = _regime_at(t_pd, regime_df)
                        color = {"UPTREND": "rgba(42,120,214,0.08)", "DOWNTREND": "rgba(227,73,72,0.08)", "RANGE": "rgba(195,194,183,0.08)"}.get(r, "rgba(154,160,166,0.08)")
                        fig.add_vrect(
                            x0=t_ms - half_tf_ms,
                            x1=t_ms + half_tf_ms,
                            fillcolor=color,
                            layer="below",
                            line_width=0,
                        )

                fig.update_layout(
                    height=600,
                    plot_bgcolor="#1a1d24",
                    paper_bgcolor="#1a1d24",
                    font=dict(color="#e8eaed"),
                    margin=dict(t=40, b=40, l=60, r=60),
                    xaxis_title="Time",
                    yaxis_title="Price",
                    xaxis_rangeslider_visible=False,
                    hovermode="x unified",
                    showlegend=True,
                )

                st.plotly_chart(fig, use_container_width=True)

                # Trade Info Panel
                st.markdown("### Trade Details")
                col_info1, col_info2 = st.columns(2)

                with col_info1:
                    st.markdown(f'<div class="metric-card"><div class="label">Entry Time</div>'
                                f'<div class="value">{trade["entry"].strftime("%Y-%m-%d %H:%M")}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">Exit Time</div>'
                                f'<div class="value">{trade["exit"].strftime("%Y-%m-%d %H:%M")}</div></div>', unsafe_allow_html=True)
                    dir_str = "LONG" if trade["dir"] == 1 else "SHORT"
                    st.markdown(f'<div class="metric-card"><div class="label">Direction</div>'
                                f'<div class="value">{dir_str}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">Lot / Oz</div>'
                                f'<div class="value">{trade["lot"]:.2f} / {trade["oz"]:.1f}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">Entry Price</div>'
                                f'<div class="value">{trade["entry_px"]:.5f}</div></div>', unsafe_allow_html=True)
                    exit_px = trade["entry_px"] + trade["pl"] / trade["oz"] if trade["oz"] else trade["entry_px"]
                    st.markdown(f'<div class="metric-card"><div class="label">Exit Price</div>'
                                f'<div class="value">{exit_px:.5f}</div></div>', unsafe_allow_html=True)

                with col_info2:
                    pl_color = "pos" if trade["pl"] >= 0 else "neg"
                    pl_val = f"${trade['pl']:+.2f}"
                    st.markdown(f'<div class="metric-card"><div class="label">P/L</div>'
                                f'<div class="value">{pl_val}</div>'
                                f'<div class="delta {pl_color}">{pl_val}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">MAE</div>'
                                f'<div class="value">${trade["mae"]:.2f}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">MFE</div>'
                                f'<div class="value">${trade["mfe"]:.2f}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">Duration</div>'
                                f'<div class="value">{int(trade["dur_min"])} min</div></div>', unsafe_allow_html=True)
                    regime = trade.get("regime_at_entry", "N/A")
                    badge_cls = {"UPTREND": "regime-uptrend", "DOWNTREND": "regime-downtrend", "RANGE": "regime-range"}.get(regime, "")
                    st.markdown(f'<div class="metric-card"><div class="label">Regime</div>'
                                f'<div class="value"><span class="regime-badge {badge_cls}">{regime}</span></div></div>', unsafe_allow_html=True)
                    boost_str = "YES" if trade.get("boost", False) else "NO"
                    st.markdown(f'<div class="metric-card"><div class="label">Boost</div>'
                                f'<div class="value">{boost_str}</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card"><div class="label">Exit Reason</div>'
                                f'<div class="value">{trade.get("reason", "N/A")}</div></div>', unsafe_allow_html=True)

                # Filter verdicts (if signals DataFrame available in session state)
                if "gm_backtest_signals" in st.session_state and st.session_state.gm_backtest_signals is not None:
                    S = st.session_state.gm_backtest_signals
                    # Find the signal for this trade (match by entry time)
                    trade_tm = int(trade["entry"].value // 60e9)
                    sig_row = S[S["tm"] == trade_tm]
                    if not sig_row.empty:
                        sig = sig_row.iloc[0]
                        st.markdown("### Filter Verdicts")
                        filter_cols = st.columns(6)
                        filters = [
                            ("ATR Regime", sig.get("f_atr", False)),
                            ("RSI Extreme", sig.get("f_xb", False)),
                            ("Trend", sig.get("f_tr", False)),
                            ("EMA Gate", sig.get("f_ema", False)),
                            ("POC Bias", sig.get("f_poc", False)),
                            ("ATR Floor", sig.get("f_atr_floor", False)),
                        ]
                        for i, (name, passed) in enumerate(filters):
                            with filter_cols[i]:
                                color = "#26a69a" if passed else "#ef5350"
                                icon = "✅" if passed else "❌"
                                st.markdown(f'<div class="metric-card" style="text-align:center;">'
                                            f'<div class="label">{name}</div>'
                                            f'<div class="value" style="color:{color};">{icon}</div></div>', unsafe_allow_html=True)

# =============================================================================
# TAB 6: LIVE TRADING
# =============================================================================
with tab_live:
    st.markdown('<div class="tab-header"><h2>🔴 Live Trading</h2>'
                '<p>Run the Goldmine strategy live (or dry-run) through MT5 with the regime filter active.</p></div>',
                unsafe_allow_html=True)

    if gm is None or mt5 is None:
        st.error(f"Strategy module unavailable: {_IMPORT_ERROR}" if gm is None else "MetaTrader5 package not installed")
    elif not st.session_state.gm_mt5_connected:
        st.info("👈 Connect to MT5 from the sidebar first, then start the bot here.")
    else:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            dry_run = st.toggle("Dry-run mode (no orders)", value=True, help="Log decisions only — safe to test")
        with col_b:
            if st.button("▶️ Start Bot", disabled=st.session_state.gm_live_running,
                         type="primary", use_container_width=True):
                st.session_state.gm_live_running = True
                st.session_state.gm_live_log = []
                def _live_loop():
                    import MetaTrader5 as _mt5
                    cfg_live = gm.Config()
                    cfg_live.symbol = cfg["symbol"]
                    cfg_live.lot = cfg["lot"]
                    cfg_live.legs = cfg["legs"]
                    cfg_live.daily_target = cfg["daily_target"]
                    cfg_live.daily_loss_limit = cfg["daily_loss_limit"]
                    cfg_live.max_trade_hours = cfg["max_hours"]
                    cfg_live.boost = cfg["boost"]
                    cfg_live.compounding = cfg["compound"]
                    # ATR Floor Filter
                    cfg_live.atr_floor = cfg.get("atr_floor", 4.0)
                    cfg_live.atr_floor_mode = cfg.get("atr_floor_mode", "dollar")
                    cfg_live.atr_floor_percentile = cfg.get("atr_floor_percentile", 20.0)
                    cfg_live.atr_floor_lookback = cfg.get("atr_floor_lookback", 200)
                    # ML Exit Model
                    cfg_live.ml_enabled = cfg.get("ml_enabled", False)
                    cfg_live.ml_threshold = cfg.get("ml_threshold", 0.30)
                    cfg_live.ml_max_consecutive_losses = cfg.get("ml_max_losses", 3)
                    # terminal already connected via session state; keep using it
                    bot = gm.Bot(cfg_live, dry_run=dry_run)
                    while st.session_state.gm_live_running:
                        if not st.session_state.gm_mt5_connected:
                            break
                        tick = _mt5.symbol_info_tick(cfg_live.symbol)
                        if tick:
                            bot.on_tick(tick)
                            st.session_state.gm_positions = [
                                dict(ticket=p.ticket, type=p.type, volume=p.volume,
                                     price_open=p.price_open, profit=p.profit,
                                     symbol=p.symbol, magic=p.magic)
                                for p in (_mt5.positions_get(symbol=cfg_live.symbol) or ())
                                if p.magic == cfg_live.magic
                            ]
                            st.session_state.gm_last_refresh = datetime.now()
                        time.sleep(cfg_live.poll_seconds)
                t = threading.Thread(target=_live_loop, daemon=True)
                st.session_state.gm_live_thread = t
                t.start()
                st.success("Bot started (dry-run)" if dry_run else "Bot started — LIVE trading!")
        with col_c:
            if st.button("⏹️ Stop Bot", disabled=not st.session_state.gm_live_running,
                         use_container_width=True):
                st.session_state.gm_live_running = False
                st.info("Bot stopping…")

        st.divider()
        st.markdown("### Live Status")
        l1, l2, l3, l4 = st.columns(4)
        with l1:
            st.markdown(f'<div class="metric-card"><div class="label">Bot Status</div>'
                        f'<div class="value">{"RUNNING" if st.session_state.gm_live_running else "STOPPED"}</div>'
                        f'<div class="small-note">{"dry-run" if dry_run else "LIVE"}</div></div>', unsafe_allow_html=True)
        with l2:
            st.markdown(f'<div class="metric-card"><div class="label">Open Positions</div>'
                        f'<div class="value">{len(st.session_state.gm_positions)}</div></div>', unsafe_allow_html=True)
        with l3:
            tot_profit = sum(p["profit"] for p in st.session_state.gm_positions)
            st.markdown(f'<div class="metric-card"><div class="label">Floating P/L</div>'
                        f'<div class="value">{_fmt_currency(tot_profit)}</div></div>', unsafe_allow_html=True)
        with l4:
            st.markdown(f'<div class="metric-card"><div class="label">Last Refresh</div>'
                        f'<div class="value">{st.session_state.gm_last_refresh.strftime("%H:%M:%S") if st.session_state.gm_last_refresh else "—"}</div></div>', unsafe_allow_html=True)

        st.markdown("### Open Positions")
        if st.session_state.gm_positions:
            pdisp = pd.DataFrame(st.session_state.gm_positions)
            pdisp["type"] = pdisp["type"].map({0: "BUY", 1: "SELL"})
            st.dataframe(pdisp, use_container_width=True, hide_index=True)
        else:
            st.caption("No open positions.")

        st.markdown("### Bot Log")
        if st.session_state.gm_live_log:
            for line in st.session_state.gm_live_log[-50:]:
                st.code(line)
        else:
            st.caption("Log appears here once the bot is running.")

# =============================================================================
# TAB 6: SETTINGS
# =============================================================================
with tab_settings:
    st.markdown('<div class="tab-header"><h2>🛠 Settings</h2>'
                '<p>Configure strategy parameters and the regime filter.</p></div>', unsafe_allow_html=True)

    st.markdown("### Regime Filter Rules")
    st.markdown("""
    - **DOWNTREND regime** → only allow SHORT (reverse) entries
    - **UPTREND regime** → only allow LONG (reverse) entries
    - **RANGE regime** → ⛔ skip new entries (preserves the edge)

    Backtest result (2025-01-01 → 2026-10-30): skipping RANGE keeps **94% of net profit** on **60% of trades**, raising win rate from 77.4% → 80.4% and avg/trade from $22.45 → $34.95.
    """)

    st.markdown("### Default Filter Configuration")
    st.markdown("""
    **Active by default (research-validated):**
    - **ATR Floor: $4/oz (dollar mode)** — blocks quiet-market signals (2023 regime), keeps 2024-2026 volatile markets
    - **ML Exit Model: Disabled** — not statistically significant on holdout (p=0.97)

    **Optional / toggleable:**
    - **ML Exit Model** — enable with `--ml-enabled` (threshold 0.30, circuit breaker 3 losses/day)
    - **ATR Floor modes** — dollar (default), natr (% of price), adaptive (rolling percentile)
    - **ML Regime Filter (sidebar)** — skip RANGE regime trades (UPTREND/DOWNTREND only)
    """)

    st.markdown("### Strategy Parameters (applied to backtest & live)")
    st.json(cfg)

    st.markdown("### Files")
    st.code(f"Strategy module: {HERE / 'goldmine_standalone.py'}")
    st.code(f"Model bundle: {HERE.parent / 'models' / 'reversion_bundle.joblib'}")
    st.code(f"Trade log (backtest): {HERE / 'GMStandalone_backtest_trades.csv'}")
    st.code(f"Enriched log (with regime): {HERE / 'GMStandalone_trades_with_regime.csv'}")
