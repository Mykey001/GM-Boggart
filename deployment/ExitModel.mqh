//+------------------------------------------------------------------+
//| ExitModel.mqh - ONNX Exit/Hold Model for Goldmine EA            |
//| Predicts P(target hit) at 30m post-entry                         |
//| If P < threshold: exit early at current P/L                     |
//| If P >= threshold: hold to target/time stop/loss limit          |
//+------------------------------------------------------------------+
#property copyright "Goldmine ML Project"
#property link      ""
#property version   "1.00"
#property strict

#include <Arrays\ArrayObj.mqh>

//--- ONNX Runtime imports (requires ort.dll in MT5 Files folder)
#import "ort.dll"
   int OrtCreateSession(const string model_path, int& session);
   int OrtRun(int session, const string input_name, double& input[], int input_size, double& output[]);
   void OrtReleaseSession(int session);
#import

//--- Model configuration
#define MODEL_FILE          "exit_model.onnx"
#define INPUT_NAME          "float_input"
#define OUTPUT_NAME         "variable"   // ONNX output name (check deploy_config.json)
#define N_FEATURES          23
#define THRESHOLD           0.30

//--- Feature indices (must match feature_list.json order)
enum FeatureIndex {
   FEAT_MFE_30M           = 0,
   FEAT_MAE_30M           = 1,
   FEAT_MFE_MAE_RATIO_30M = 2,
   FEAT_CURRENT_PL_30M    = 3,
   FEAT_MFE_30M_NORM      = 4,
   FEAT_MAE_30M_NORM      = 5,
   FEAT_CURRENT_PL_30M_NORM = 6,
   FEAT_DIST_TO_TARGET_30M = 7,
   FEAT_DIST_TO_LOSS_30M   = 8,
   FEAT_DIST_TO_TARGET_NORM = 9,
   FEAT_DIST_TO_LOSS_NORM  = 10,
   FEAT_RV_30M            = 11,
   FEAT_RV_30M_NORM       = 12,
   FEAT_SKEW_30M          = 13,
   FEAT_KURT_30M          = 14,
   FEAT_DOWN_SHARE_30M    = 15,
   FEAT_WICK_ASYM_30M     = 16,
   FEAT_LEVERAGE_30M      = 17,
   FEAT_BARS_IN_WINDOW    = 18,
   FEAT_WINDOW_COMPLETE   = 19,
   FEAT_ENTRY_HOUR        = 20,
   FEAT_ENTRY_DOW         = 21,
   FEAT_DIR               = 22
   // Add remaining features if needed
};

//+------------------------------------------------------------------+
//| Exit Model Class                                                 |
//+------------------------------------------------------------------+
class CExitModel {
private:
   int               m_session;           // ONNX session handle
   bool              m_initialized;       // Initialization flag
   string            m_model_path;        // Path to ONNX model
   double            m_threshold;         // Decision threshold
   double            m_features[N_FEATURES]; // Feature buffer
   datetime          m_entry_time;        // Trade entry time
   int               m_direction;         // Trade direction (1=BUY, -1=SELL)
   double            m_entry_price;       // Entry price
   double            m_oz;                // Ounces in trade
   bool              m_exit_triggered;    // Early exit flag

   // 30-minute window data collection
   double            m_highs_30m[];
   double            m_lows_30m[];
   double            m_closes_30m[];
   double            m_opens_30m[];
   int               m_bars_collected;    // Number of M1 bars collected

public:
   //--- Constructor
   CExitModel() : m_session(0), m_initialized(false), m_threshold(THRESHOLD),
                  m_entry_time(0), m_direction(0), m_entry_price(0), m_oz(0),
                  m_exit_triggered(false), m_bars_collected(0) {
      ArrayResize(m_highs_30m, 30);
      ArrayResize(m_lows_30m, 30);
      ArrayResize(m_closes_30m, 30);
      ArrayResize(m_opens_30m, 30);
      ArrayInitialize(m_features, 0.0);
   }

   //--- Destructor
   ~CExitModel() {
      if(m_session != 0) OrtReleaseSession(m_session);
   }

   //--- Initialize model
   bool Init(const string model_filename = MODEL_FILE, double threshold = THRESHOLD) {
      m_model_path = TerminalInfoString(TERMINAL_DATA_PATH) + "\\MQL5\\Files\\" + model_filename;
      m_threshold = threshold;

      int result = OrtCreateSession(m_model_path, m_session);
      if(result != 0) {
         Print("ExitModel: Failed to load ONNX model from ", m_model_path, " error: ", result);
         return false;
      }

      m_initialized = true;
      Print("ExitModel: ONNX model loaded successfully from ", m_model_path);
      Print("ExitModel: Threshold = ", DoubleToString(m_threshold, 2));
      return true;
   }

   //--- Start tracking a new trade
   void OnTradeOpen(datetime entry_time, int direction, double entry_price, double oz) {
      m_entry_time = entry_time;
      m_direction = direction;
      m_entry_price = entry_price;
      m_oz = oz;
      m_exit_triggered = false;
      m_bars_collected = 0;
      ArrayInitialize(m_highs_30m, 0.0);
      ArrayInitialize(m_lows_30m, 0.0);
      ArrayInitialize(m_closes_30m, 0.0);
      ArrayInitialize(m_opens_30m, 0.0);
      ArrayInitialize(m_features, 0.0);
   }

   //--- Collect M1 bar data (call on each new M1 bar)
   void OnM1Bar(double high, double low, double close, double open) {
      if(m_bars_collected < 30) {
         m_highs_30m[m_bars_collected] = high;
         m_lows_30m[m_bars_collected] = low;
         m_closes_30m[m_bars_collected] = close;
         m_opens_30m[m_bars_collected] = open;
         m_bars_collected++;
      }
   }

   //--- Check if 30 minutes elapsed and compute prediction
   bool CheckEarlyExit(datetime current_time, double current_price, double current_high, double current_low,
                       int& exit_reason, double& early_pl) {
      // Check if 30 minutes passed since entry
      int minutes_elapsed = (int)((current_time - m_entry_time) / 60);
      if(minutes_elapsed < 30) return false;
      if(m_exit_triggered) return false; // Already triggered

      // Update with current incomplete bar
      if(m_bars_collected < 30) {
         m_highs_30m[m_bars_collected] = current_high;
         m_lows_30m[m_bars_collected] = current_low;
         m_closes_30m[m_bars_collected] = current_price;
         m_opens_30m[m_bars_collected] = (m_bars_collected == 0) ? m_entry_price : m_closes_30m[m_bars_collected - 1];
         m_bars_collected++;
      }

      // Compute features
      ComputeFeatures(current_price);

      // Run inference
      double proba = Predict();
      if(proba < 0) return false; // Inference failed

      // Decision
      if(proba < m_threshold) {
         // EXIT EARLY
         m_exit_triggered = true;
         exit_reason = 1; // MODEL_EARLY_EXIT

         // Calculate P/L at 30m
         double current_pl = (m_direction == 1) ? (current_price - m_entry_price) : (m_entry_price - current_price);
         early_pl = current_pl * m_oz;

         Print("ExitModel: EARLY EXIT triggered. P(target)=", DoubleToString(proba, 3),
               " < ", DoubleToString(m_threshold, 2), " P/L=$", DoubleToString(early_pl, 2));
         return true;
      } else {
         // HOLD TO TARGET/STOP
         Print("ExitModel: HOLD. P(target)=", DoubleToString(proba, 3), " >= ", DoubleToString(m_threshold, 2));
         return false;
      }
   }

private:
   //--- Compute 30-minute features
   void ComputeFeatures(double current_price) {
      if(m_bars_collected < 10) return; // Need minimum bars

      // --- MFE / MAE at 30m ---
      double mfe_30m = 0, mae_30m = 0;
      double current_pl_30m = 0;

      if(m_direction == 1) { // BUY
         for(int i = 0; i < m_bars_collected; i++) {
            double mfe_bar = m_highs_30m[i] - m_entry_price;
            double mae_bar = m_entry_price - m_lows_30m[i];
            if(mfe_bar > mfe_30m) mfe_30m = mfe_bar;
            if(mae_bar > mae_30m) mae_30m = mae_bar;
         }
         current_pl_30m = current_price - m_entry_price;
      } else { // SELL
         for(int i = 0; i < m_bars_collected; i++) {
            double mfe_bar = m_entry_price - m_lows_30m[i];
            double mae_bar = m_highs_30m[i] - m_entry_price;
            if(mfe_bar > mfe_30m) mfe_30m = mfe_bar;
            if(mae_bar > mae_30m) mae_30m = mae_bar;
         }
         current_pl_30m = m_entry_price - current_price;
      }

      // --- Returns & Volatility ---
      double rv_30m = 0, skew_30m = 0, kurt_30m = 0;
      double down_share_30m = 0, wick_asym_30m = 0, leverage_30m = 1.0;

      if(m_bars_collected > 1) {
         double log_rets[30];
         int n_rets = 0;
         for(int i = 1; i < m_bars_collected; i++) {
            if(m_closes_30m[i-1] > 0) {
               log_rets[n_rets++] = MathLog(m_closes_30m[i] / m_closes_30m[i-1]);
            }
         }

         if(n_rets > 1) {
            double mean_ret = 0;
            for(int i = 0; i < n_rets; i++) mean_ret += log_rets[i];
            mean_ret /= n_rets;

            double var = 0, skew_sum = 0, kurt_sum = 0;
            for(int i = 0; i < n_rets; i++) {
               double d = log_rets[i] - mean_ret;
               var += d * d;
               skew_sum += d * d * d;
               kurt_sum += d * d * d * d;
            }
            var /= n_rets;
            rv_30m = var;

            if(var > 0) {
               double std_dev = MathSqrt(var);
               skew_30m = skew_sum / n_rets / (std_dev * std_dev * std_dev);
               kurt_30m = kurt_sum / n_rets / (var * var) - 3.0;
            }
         }

         // Down share
         int down_count = 0;
         for(int i = 1; i < m_bars_collected; i++) {
            if(m_closes_30m[i] < m_closes_30m[i-1]) down_count++;
         }
         down_share_30m = (double)down_count / (m_bars_collected - 1);

         // Wick asymmetry
         double upper_sum = 0, lower_sum = 0, range_sum = 0;
         for(int i = 0; i < m_bars_collected; i++) {
            double upper = m_highs_30m[i] - fmax(m_opens_30m[i], m_closes_30m[i]);
            double lower = fmin(m_opens_30m[i], m_closes_30m[i]) - m_lows_30m[i];
            double range = m_highs_30m[i] - m_lows_30m[i];
            upper_sum += upper;
            lower_sum += lower;
            range_sum += range;
         }
         if(range_sum > 0) wick_asym_30m = (upper_sum - lower_sum) / range_sum;

         // Leverage effect
         double neg_var = 0, pos_var = 0;
         int neg_count = 0, pos_count = 0;
         for(int i = 0; i < n_rets; i++) {
            if(log_rets[i] < 0) { neg_var += log_rets[i] * log_rets[i]; neg_count++; }
            else { pos_var += log_rets[i] * log_rets[i]; pos_count++; }
         }
         if(neg_count > 1 && pos_count > 1) {
            leverage_30m = MathSqrt(neg_var / neg_count) / MathSqrt(pos_var / pos_count);
         }
      }

      // --- Fill feature array ---
      // Normalize by entry price
      double price_scale = m_entry_price / 10000.0;

      // Target/loss distances
      double target_per_oz = 100.0 / m_oz;
      double loss_limit_per_oz = 1000.0 / m_oz;
      double dist_to_target = target_per_oz - current_pl_30m;
      double dist_to_loss = current_pl_30m + loss_limit_per_oz;

      // Entry context
      MqlDateTime dt;
      TimeCurrent(dt);
      int entry_hour = dt.hour;
      int entry_dow = dt.day_of_week;

      // Fill features (match feature_list.json order)
      m_features[FEAT_MFE_30M] = mfe_30m;
      m_features[FEAT_MAE_30M] = -mae_30m;
      m_features[FEAT_MFE_MAE_RATIO_30M] = (mae_30m > 0) ? mfe_30m / mae_30m : 100.0;
      m_features[FEAT_CURRENT_PL_30M] = current_pl_30m;
      m_features[FEAT_MFE_30M_NORM] = mfe_30m / m_entry_price;
      m_features[FEAT_MAE_30M_NORM] = -mae_30m / m_entry_price;
      m_features[FEAT_CURRENT_PL_30M_NORM] = current_pl_30m / m_entry_price;
      m_features[FEAT_DIST_TO_TARGET_30M] = dist_to_target;
      m_features[FEAT_DIST_TO_LOSS_30M] = dist_to_loss;
      m_features[FEAT_DIST_TO_TARGET_NORM] = dist_to_target / m_entry_price;
      m_features[FEAT_DIST_TO_LOSS_NORM] = dist_to_loss / m_entry_price;
      m_features[FEAT_RV_30M] = rv_30m;
      m_features[FEAT_RV_30M_NORM] = rv_30m / (price_scale * price_scale);
      m_features[FEAT_SKEW_30M] = skew_30m;
      m_features[FEAT_KURT_30M] = kurt_30m;
      m_features[FEAT_DOWN_SHARE_30M] = down_share_30m;
      m_features[FEAT_WICK_ASYM_30M] = wick_asym_30m;
      m_features[FEAT_LEVERAGE_30M] = leverage_30m;
      m_features[FEAT_BARS_IN_WINDOW] = m_bars_collected;
      m_features[FEAT_WINDOW_COMPLETE] = (m_bars_collected >= 25) ? 1.0 : 0.0;
      m_features[FEAT_ENTRY_HOUR] = entry_hour;
      m_features[FEAT_ENTRY_DOW] = entry_dow;
      m_features[FEAT_DIR] = m_direction;
   }

   //--- Run ONNX inference
   double Predict() {
      if(!m_initialized || m_session == 0) return -1.0;

      double output[1];
      int result = OrtRun(m_session, INPUT_NAME, m_features, N_FEATURES, output);
      if(result != 0) {
         Print("ExitModel: ONNX inference failed, error: ", result);
         return -1.0;
      }

      return output[0]; // Probability of target hit
   }
};

//+------------------------------------------------------------------+
//| Integration helper for Goldmine EA                               |
//+------------------------------------------------------------------+
class CGoldmineExitModel {
private:
   CExitModel m_model;
   bool       m_active;

public:
   CGoldmineExitModel() : m_active(false) {}

   bool Init() {
      m_active = m_model.Init();
      return m_active;
   }

   void OnTradeOpen(datetime entry_time, int direction, double entry_price, double oz) {
      if(m_active) m_model.OnTradeOpen(entry_time, direction, entry_price, oz);
   }

   void OnM1Bar(double high, double low, double close, double open) {
      if(m_active) m_model.OnM1Bar(high, low, close, open);
   }

   bool CheckEarlyExit(datetime current_time, double current_price, double current_high, double current_low,
                       int& exit_reason, double& early_pl) {
      if(!m_active) return false;
      return m_model.CheckEarlyExit(current_time, current_price, current_high, current_low, exit_reason, early_pl);
   }

   void Deinit() {
      // Cleanup handled by destructors
   }
};

#endif // EXIT_MODEL_MQH