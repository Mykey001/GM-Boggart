"""
Integration Example: Adding ML Exit Model to goldmine_standalone.py

This shows how to integrate the ONNX exit model into the live trading loop.
The model predicts P(target hit) at 30m post-entry.
If P < threshold (0.30): exit early at current P/L
If P >= threshold: hold to target/time stop/loss limit
"""

# ============================================================
# CHANGES TO goldmine_standalone.py
# ============================================================

"""
1. ADD IMPORTS at top:
import onnxruntime as ort
import numpy as np

2. ADD MODEL LOADING in Bot.__init__:
class Bot:
    def __init__(self, cfg, dry_run):
        ...
        self.ml_model = self._load_ml_model()
        self.ml_active = self.ml_model is not None
        self.ml_features_buffer = []  # Collect M1 bars for 30m window
        self.ml_entry_data = None     # Store entry context

    def _load_ml_model(self):
        try:
            model_path = os.path.join(HERE, "exit_model.onnx")
            if not os.path.exists(model_path):
                log.warning("ML model not found at %s", model_path)
                return None
            session = ort.InferenceSession(model_path)
            log.info("ML Exit Model loaded from %s", model_path)
            return session
        except Exception as e:
            log.warning("Failed to load ML model: %s", e)
            return None

3. ADD FEATURE COLLECTION in on_tick (after basket opened):
    def on_tick(self, tick):
        ...
        # Collect M1 bars for ML model
        if self.ml_active and self.s["basket"] is not None:
            self._collect_ml_bar(tick)

            # Check early exit at 30m mark
            if self._ml_check_early_exit(tick):
                return  # Basket closed, skip rest

4. ADD HELPER METHODS:
    def _collect_ml_bar(self, tick):
        '''Collect M1 bar data for 30-minute window.'''
        # This would need to be called on each new M1 bar
        # For simplicity, we can use copy_rates_from_pos for M1
        pass

    def _ml_check_early_exit(self, tick):
        '''Check if 30 minutes elapsed and run ML inference.'''
        basket = self.s["basket"]
        if basket is None: return False

        minutes_elapsed = (tick.time - basket["open_time"]) / 60
        if minutes_elapsed < 30: return False

        # Get 30m window data from M1
        m1 = self.rates(1, 30)  # Last 30 M1 bars including current
        if m1 is None or len(m1) < 25: return False

        # Compute features
        features = self._compute_ml_features(m1, basket, tick)
        if features is None: return False

        # Run inference
        input_name = self.ml_model.get_inputs()[0].name
        output_name = self.ml_model.get_outputs()[0].name
        proba = self.ml_model.run([output_name], {input_name: features.reshape(1, -1).astype(np.float32)})[0][0]

        # Decision
        if proba < 0.30:  # Threshold
            self.close_basket(tick.time, f"ML Early Exit (P={proba:.3f})")
            return True
        return False

    def _compute_ml_features(self, m1, basket, tick):
        '''Compute 23 features matching feature_list.json order.'''
        direction = basket["dir"]
        entry_price = basket["snap"]["price"]
        oz = basket["oz"]

        highs = m1["high"]
        lows = m1["low"]
        closes = m1["close"]
        opens = m1["open"]

        # MFE/MAE
        if direction == 1:  # BUY
            mfe = (highs - entry_price).max()
            mae = (entry_price - lows).max()
            current_pl = closes[-1] - entry_price
        else:  # SELL
            mfe = (entry_price - lows).max()
            mae = (highs - entry_price).max()
            current_pl = entry_price - closes[-1]

        mae_abs = max(abs(mae), 1e-10)
        mfe_mae_ratio = mfe / mae_abs

        # Volatility
        log_rets = np.diff(np.log(closes))
        rv = np.sum(log_rets**2) if len(log_rets) > 0 else 0
        skew = pd.Series(log_rets).skew() if len(log_rets) > 2 else 0
        kurt = pd.Series(log_rets).kurtosis() if len(log_rets) > 3 else 0

        down_share = (np.diff(closes) < 0).mean() if len(closes) > 1 else 0.5

        upper_wicks = highs - np.maximum(opens, closes)
        lower_wicks = np.minimum(opens, closes) - lows
        wick_asym = (upper_wicks - lower_wicks).mean() / (highs - lows).mean() if (highs - lows).mean() > 0 else 0

        neg_rets = log_rets[log_rets < 0]
        pos_rets = log_rets[log_rets > 0]
        leverage = (neg_rets.std() / pos_rets.std()) if len(pos_rets) > 1 and len(neg_rets) > 1 and pos_rets.std() > 0 else 1.0

        # Distances
        target_per_oz = 100.0 / oz
        loss_limit_per_oz = 1000.0 / oz
        dist_to_target = target_per_oz - current_pl
        dist_to_loss = current_pl + loss_limit_per_oz

        price_scale = entry_price / 10000.0

        # Entry context
        dt = datetime.fromtimestamp(tick.time, tz=timezone.utc)
        entry_hour = dt.hour
        entry_dow = dt.weekday()

        # Build feature vector (must match feature_list.json order)
        features = np.array([
            mfe,                    # mfe_30m
            -abs(mae),              # mae_30m
            mfe_mae_ratio,          # mfe_mae_ratio_30m
            current_pl,             # current_pl_30m
            mfe / entry_price,      # mfe_30m_norm
            -abs(mae) / entry_price, # mae_30m_norm
            current_pl / entry_price, # current_pl_30m_norm
            dist_to_target,         # dist_to_target_30m
            dist_to_loss,           # dist_to_loss_30m
            dist_to_target / entry_price,  # dist_to_target_norm
            dist_to_loss / entry_price,    # dist_to_loss_norm
            rv,                     # rv_30m
            rv / (price_scale**2),  # rv_30m_norm
            skew,                   # skew_30m
            kurt,                   # kurt_30m
            down_share,             # down_share_30m
            wick_asym,              # wick_asym_30m
            leverage,               # leverage_30m
            len(closes),            # bars_in_window
            1.0 if len(closes) >= 25 else 0.0,  # window_complete
            entry_hour,             # entry_hour
            entry_dow,              # entry_dow
            direction               # dir
        ], dtype=np.float32)

        return features

"""

# ============================================================
# DEPLOYMENT CHECKLIST
# ============================================================

DEPLOYMENT_STEPS = """
1. COPY FILES TO MT5:
   - exit_model.onnx -> %APPDATA%/MetaQuotes/Terminal/<TERMINAL_ID>/MQL5/Files/
   - ort.dll -> Same folder (download from onnxruntime GitHub releases)

2. IN MQL5 EA (MoneyMaker.mq5):
   #include "ExitModel.mqh"
   CGoldmineExitModel ml_exit;

   int OnInit() {
      if(!ml_exit.Init()) {
         Print("ML Exit Model failed to load - running without ML");
      }
      return INIT_SUCCEEDED;
   }

   void OnTick() {
      // ... existing code ...

      // After opening basket
      if(basket_just_opened) {
         ml_exit.OnTradeOpen(TimeCurrent(), direction, entry_price, oz);
      }

      // On each M1 bar (or tick with time check)
      if(new_m1_bar) {
         ml_exit.OnM1Bar(high, low, close, open);
      }

      // Check early exit
      int exit_reason; double early_pl;
      if(ml_exit.CheckEarlyExit(TimeCurrent(), Bid, High[0], Low[0], exit_reason, early_pl)) {
         // Early exit triggered - basket already closed by ML
      }
   }

3. RISK CONTROLS (MANDATORY):
   - Max model P/L loss per day: $200 (circuit breaker)
   - Disable ML if 3 consecutive early exits lose money
   - Fallback to native exits if ONNX inference fails
   - Log every ML decision for audit

4. MONITORING:
   - Track P(target) distribution daily
   - Compare ML early exit P/L vs baseline
   - Alert if model P/L < baseline for 5 consecutive days
"""

if __name__ == "__main__":
    print("Integration example for goldmine_standalone.py")
    print("See DEPLOYMENT_STEPS above for full instructions")
    print("\nFiles created:")
    print("  ml_project/deployment/exit_model.onnx")
    print("  ml_project/deployment/deploy_config.json")
    print("  ml_project/deployment/ExitModel.mqh")
    print("  ml_project/deployment/integration_example.py (this file)")