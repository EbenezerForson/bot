import MetaTrader5 as mt5
import pandas as pd
import pandas_ta as ta
import numpy as np
import time
import os
import csv
import requests
import xgboost as xgb
from datetime import datetime, timezone, timedelta
import pytz

# ==============================================================================
# --- 1. GLOBAL SETTINGS & TRADING CONSTANTS (V9.0) ---
# ==============================================================================
SYMBOLS = ["XAUUSDm", "GBPUSDm", "US500m"]
DXY_SYMBOL = "DXYm"
MAGIC_NUMBER = 998877

# TIMEFRAMES
TIMEFRAME_M1 = mt5.TIMEFRAME_M1
TIMEFRAME_M5 = mt5.TIMEFRAME_M5
TIMEFRAME_M15 = mt5.TIMEFRAME_M15
TIMEFRAME_M30 = mt5.TIMEFRAME_M30
TIMEFRAME_H1 = mt5.TIMEFRAME_H1
TIMEFRAME_H4 = mt5.TIMEFRAME_H4

# RISK MANAGEMENT
RISK_PER_TRADE_PCT = 1.0
RR_TARGETS = [1.0, 2.0]        # Default RR (Replaced by ML if high confidence)
MAX_SETS_PER_DAY = 15
KILL_SWITCH_SEC = 300
MAX_SPREAD_GOLD = 0.45
MAX_SPREAD_FOREX = 0.00020
MAX_SPREAD_US500 = 1.0

# V9.0 INDICATOR PARAMETERS
EMA_PERIOD = 200
EMA_FAST = 20
RSI_PERIOD = 14
ATR_PERIOD = 14
BB_LENGTH = 20
BB_STD = 3.0

# BILL WILLIAMS ALLIGATOR (Jaw, Teeth, Lips)
ALLIGATOR_CONF = {
    'jaw': {'period': 13, 'shift': 8},
    'teeth': {'period': 8, 'shift': 5},
    'lips': {'period': 5, 'shift': 3}
}

# ENGINE SETTINGS
ENGULFING_RATIO = 1.17
RVOL_THRESHOLD = 1.5
EMA_PROXIMITY = 0.05
RSI_OB = 70
RSI_OS = 30

# TELEGRAM CONFIG (Fill these in)
TELEGRAM_TOKEN = "YOUR_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"

# ML SETTINGS
ML_MODEL_PATH = "xgboost_trading_model.json"
ML_MIN_PROB = 0.70
DATA_LOG_FILE = "trade_signals_log.csv"
RETRAIN_THRESHOLD = 50        # Train after every 50 new trades

# SESSION CONTROL (EST)
SESSION_START_HOUR = 3        # London Open (3 AM EST)
SESSION_END_HOUR = 12         # End of High Volume (12 PM EST)

# ==============================================================================
# --- 2. INSTITUTIONAL GATEKEEPER FUNCTIONS ---
# ==============================================================================

def get_asian_range():
    """
    UPGRADE: Identifies the 'Liquidity Box' from 00:00 to 08:00 GMT.
    Institutional traders often raid these levels during London Open.
    """
    try:
        # Fetch 40 candles of 15m data to ensure we cover the 8-hour Asian window
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME_15M, 0, 40)
        
        if rates is None or len(rates) == 0:
            print("⚠️ [GATEKEEPER] Unable to fetch Asian Range data.")
            return None, None
            
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # Filter for the Asian session (00:00 to 08:00 GMT)
        asian_df = df[(df['time'].dt.hour >= 0) & (df['time'].dt.hour < 8)]
        
        if not asian_df.empty:
            asian_high = asian_df['high'].max()
            asian_low = asian_df['low'].min()
            return asian_high, asian_low
            
        return None, None
        
    except Exception as e:
        print(f"❌ [GATEKEEPER] Asian Range Error: {e}")
        return None, None

def is_post_news_window():
    """Checks if we are 5 to 20 minutes AFTER a High-Impact news event."""
    if not hasattr(mt5, 'calendar_events_get'): return False
    now_utc = datetime.now(timezone.utc)
    try:
        events = mt5.calendar_events_get(calendar_importance=mt5.CALENDAR_IMPORTANCE_HIGH, currency="USD")
        if events:
            for event in events:
                event_time = datetime.fromtimestamp(event.time, tz=timezone.utc)
                if timedelta(minutes=5) <= (now_utc - event_time) <= timedelta(minutes=20):
                    return True
        return False
    except Exception: return False

def is_news_active():
    """
    Checks the MT5 Economic Calendar for High-Impact USD news.
    Prevents trading within 30 minutes of major releases.
    """
    if not hasattr(mt5, 'calendar_events_get'): 
        return False
        
    now_utc = datetime.now(timezone.utc)
    start_search = now_utc - timedelta(minutes=30)
    end_search = now_utc + timedelta(minutes=30)
    
    try:
        # Look for High-Importance USD events
        events = mt5.calendar_events_get(
            calendar_importance=mt5.CALENDAR_IMPORTANCE_HIGH, 
            currency="USD"
        )
        
        if events:
            for event in events:
                event_time = datetime.fromtimestamp(event.time, tz=timezone.utc)
                if start_search <= event_time <= end_search:
                    print(f"🚫 [NEWS] High Impact Event Detected: {event.name}")
                    return True
        return False
        
    except Exception as e:
        print(f"⚠️ [NEWS] Calendar Check Error: {e}")
        return False

def is_in_session():
    """
    Wakes the bot for London/NY while avoiding dangerous 'Asian' or 'Weekend' gaps.
    Calculated based on New York Time (EST).
    """
    try:
        tz_ny = pytz.timezone('America/New_York')
        now_ny = datetime.now(tz_ny)
        
        current_hour = now_ny.hour
        
        if SESSION_START_HOUR <= current_hour < SESSION_END_HOUR:
            return True
        
        # Log why we aren't trading
        current_time_str = now_ny.strftime('%H:%M')
        print(f"💤 [SESSION] Outside Trading Window (NY Time: {current_time_str})")
        return False
        
    except Exception as e:
        print(f"⚠️ [SESSION] Check Error: {e}")
        # Default to True so we don't accidentally miss trades if the clock fails
        return True

def get_ohlc(symbol, timeframe, count):
    """Robust data-fetching with verification."""
    try:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df
    except Exception as e:
        print(f"❌ [DATA] Fetch Error for {symbol}: {e}")
        return pd.DataFrame()

def get_alligator(df):
    """Bill Williams Alligator: Jaw (13,8), Teeth (8,5), Lips (5,3)."""
    if len(df) < 20: return df
    # SMMA calculation
    df['jaw'] = df['close'].rolling(window=13).mean().shift(8)
    df['teeth'] = df['close'].rolling(window=8).mean().shift(5)
    df['lips'] = df['close'].rolling(window=5).mean().shift(3)
    return df

def detect_choch(df):
    """
    Detects 'Change of Character' (Choch).
    Bullish: Price breaks the recent Swing High after a downtrend.
    Bearish: Price breaks the recent Swing Low after an uptrend.
    """
    if len(df) < 30: return "NONE"
    
    recent = df.iloc[-15:]
    prev = df.iloc[-30:-15]
    
    swing_high = prev['high'].max()
    swing_low = prev['low'].min()
    
    curr_close = df['close'].iloc[-1]
    curr_atr = ta.atr(df['high'], df['low'], df['close'], length=14).iloc[-1]
    
    # Check for strong break (at least 0.2 ATR penetration)
    if curr_close > (swing_high + 0.2 * curr_atr):
        return "BULLISH"
    if curr_close < (swing_low - 0.2 * curr_atr):
        return "BEARISH"
        
    return "NONE"

def detect_liquidity_sweep(df):
    """Identifies candles that sweep previous extremes and reject."""
    if len(df) < 3: return "NONE"
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    
    # Bullish Sweep: Low below prev low, but close above prev low
    if last['low'] < prev['low'] and last['close'] > prev['low']:
        wick_size = last['close'] - last['low']
        body_size = abs(last['close'] - last['open'])
        if wick_size > body_size: return "BULLISH"
        
    # Bearish Sweep: High above prev high, but close below prev high
    if last['high'] > prev['high'] and last['close'] < prev['high']:
        wick_size = last['high'] - last['close']
        body_size = abs(last['close'] - last['open'])
        if wick_size > body_size: return "BEARISH"
        
    return "NONE"

def send_telegram(message):
    """Sends real-time alerts to Telegram."""
    if TELEGRAM_TOKEN == "YOUR_BOT_TOKEN": return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}
    try:
        requests.post(url, json=payload, timeout=5)
    except Exception as e:
        print(f"⚠️ [TELEGRAM] Failed: {e}")

def log_trade_data(symbol, ticket, features, outcome="PENDING"):
    """Logs trade signals and results for XGBoost retraining."""
    file_exists = os.path.isfile(DATA_LOG_FILE)
    try:
        with open(DATA_LOG_FILE, 'a', newline='') as f:
            fieldnames = ['timestamp', 'symbol', 'ticket'] + list(features.keys()) + ['outcome']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            row = {'timestamp': datetime.now().isoformat(), 'symbol': symbol, 'ticket': ticket, 'outcome': outcome}
            row.update(features)
            writer.writerow(row)
    except Exception as e:
        print(f"⚠️ [LOG] Write Error: {e}")

def update_trade_results():
    """Scans CSV for PENDING trades and updates outcomes from MT5 history."""
    if not os.path.isfile(DATA_LOG_FILE): return
    
    try:
        rows = []
        updated = False
        with open(DATA_LOG_FILE, 'r') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)
            
        for row in rows:
            if row['outcome'] == "PENDING":
                ticket = int(row['ticket'])
                # Check history for this ticket
                deals = mt5.history_deals_get(ticket=ticket)
                if deals:
                    # Look for the closing deal (entry=1)
                    for deal in deals:
                        if deal.entry == 1: # DealEntryOut
                            profit = deal.profit
                            row['outcome'] = "WIN" if profit > 0 else "LOSS"
                            updated = True
                            break
        
        if updated:
            with open(DATA_LOG_FILE, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
                print(f"🔄 [EVOLVE] CSV Outcomes Updated.")
    except Exception as e:
        print(f"⚠️ [LOG] Update Error: {e}")
    
# ==============================================================================
# --- 3. TREND, BIAS, AND CORRELATION ANALYSIS ---
# ==============================================================================

def get_dxy_trend():
    """
    UPGRADE: Correlation Veto. Checks the US Dollar Index (DXY).
    Gold and DXY almost always move in opposite directions in 2026.
    """
    try:
        # Check 10 candles of M5 data for the Dollar Index
        rates = mt5.copy_rates_from_pos(DXY_SYMBOL, mt5.TIMEFRAME_M5, 0, 10)
        
        if rates is None or len(rates) < 5:
            return "NEUTRAL"
            
        df = pd.DataFrame(rates)
        current_dxy = df['close'].iloc[-1]
        previous_dxy = df['close'].iloc[-5]
        
        if current_dxy > previous_dxy:
            return "UP"
        elif current_dxy < previous_dxy:
            return "DOWN"
        return "NEUTRAL"
        
    except Exception as e:
        print(f"⚠️ [DXY] Correlation Logic Error: {e}")
        return "NEUTRAL"

def get_fvg_levels(df):
    """
    ENGINE D: Returns the Direction, Upper, and Lower boundaries of the latest FVG.
    Scans the last 10 candles for untouched institutional gaps.
    """
    if len(df) < 5: return "NONE", 0, 0
    for i in range(2, min(10, len(df)-2)):
        if df['low'].iloc[-i] > df['high'].iloc[-(i+2)]:
            return "BULLISH", df['high'].iloc[-(i+2)], df['low'].iloc[-i]
        if df['high'].iloc[-i] < df['low'].iloc[-(i+2)]:
            return "BEARISH", df['high'].iloc[-i], df['low'].iloc[-(i+2)]
    return "NONE", 0, 0

def get_fvg_status(df):
    """
    Fair Value Gap (FVG) Detector.
    Checks for price imbalances that act as magnets or barriers.
    """
    if len(df) < 5: 
        return None
    
    # Check the last 3 completed candles for an imbalance
    # Bullish FVG: Low of Candle 3 is higher than High of Candle 1
    if df['low'].iloc[-2] > df['high'].iloc[-4]:
        return "BULLISH_FVG"
    
    # Bearish FVG: High of Candle 3 is lower than Low of Candle 1
    if df['high'].iloc[-2] < df['low'].iloc[-4]:
        return "BEARISH_FVG"
        
    return None

def get_m15_trend():
    """
    ENGINE C: Identifies the immediate trend using M15 Price Action.
    """
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME_15M, 0, 20)
        
        if rates is None or len(rates) < 10:
            return "NEUTRAL"
            
        df = pd.DataFrame(rates)
        current_close = df['close'].iloc[-1]
        past_close = df['close'].iloc[-10]
        
        if current_close > past_close:
            return "UP"
        elif current_close < past_close:
            return "DOWN"
        return "NEUTRAL"
        
    except Exception as e:
        print(f"❌ [TREND] Engine C Analysis Error: {e}")
        return "NEUTRAL"

def get_h4_trend():
    """
    UPGRADE: Multi-Timeframe Alignment using H4 Trend.
    """
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME_H4, 0, 10)
        if rates is None or len(rates) < 5: return "NEUTRAL"
        df = pd.DataFrame(rates)
        if df['close'].iloc[-1] > df['close'].iloc[-5]: return "UP"
        elif df['close'].iloc[-1] < df['close'].iloc[-5]: return "DOWN"
        return "NEUTRAL"
    except Exception as e:
        print(f"❌ [TREND] Engine Multi-TF H4 Error: {e}")
        return "NEUTRAL"

def retrain_xgboost():
    """Reads CSV, trains a new XGBoost model, and saves it."""
    if not os.path.isfile(DATA_LOG_FILE): return
    
    try:
        df = pd.read_csv(DATA_LOG_FILE)
        df = df[df['outcome'] != "PENDING"] # Only train on closed trades
        
        if len(df) < RETRAIN_THRESHOLD: return # Not enough data
        
        # 1. Prepare Features & Labels
        # Exclude metadata columns
        X = df.drop(columns=['timestamp', 'symbol', 'ticket', 'outcome'])
        y = df['outcome'].apply(lambda x: 1 if x == "WIN" else 0)
        
        # 2. Train Model
        dtrain = xgb.DMatrix(X, label=y)
        param = {'max_depth': 3, 'eta': 0.1, 'objective': 'binary:logistic', 'eval_metric': 'logloss'}
        bst = xgb.train(param, dtrain, num_boost_round=50)
        
        # 3. Save & Notify
        bst.save_model(ML_MODEL_PATH)
        send_telegram("🧬 [EVOLVE] New XGBoost Brain evolved! Multi-Sniper V9.1 updated.")
        print(f"🧬 [EVOLVE] Model retrained successfully with {len(df)} samples.")
        
    except Exception as e:
        print(f"⚠️ [ML] Retraining Error: {e}")
    """
    Uses a pre-trained XGBoost model to predict signal quality.
    If no model exists, returns a default probability (0.5).
    """
    if not os.path.isfile(ML_MODEL_PATH):
        return 0.5, 2.0 # Default prob and RR
    
    try:
        model = xgb.Booster()
        model.load_model(ML_MODEL_PATH)
        
        # Prepare feature vector
        data = np.array([list(features.values())])
        dmatrix = xgb.DMatrix(data)
        prob = model.predict(dmatrix)[0]
        
        # Determine dynamic TP2 RR
        tp2_rr = 3.0 if prob >= ML_MIN_PROB else 2.0
        return prob, tp2_rr
    except Exception as e:
        print(f"⚠️ [ML] Prediction Error: {e}")
        return 0.5, 2.0

def engine_moderate(symbol, df_m5, df_m30, df_h1):
    """Moderate Execution Engine (M5 Alligator + MTF Alignment)."""
    if df_m5.empty or df_m30.empty or df_h1.empty: return None
    
    # 1. Trend Filter: Alligator Alignment on H1/M30
    df_h1 = get_alligator(df_h1)
    df_m30 = get_alligator(df_m30)
    
    h1_trend = "UP" if df_h1['lips'].iloc[-1] > df_h1['teeth'].iloc[-1] > df_h1['jaw'].iloc[-1] else "DOWN" if df_h1['lips'].iloc[-1] < df_h1['teeth'].iloc[-1] < df_h1['jaw'].iloc[-1] else "NEUTRAL"
    m30_trend = "UP" if df_m30['lips'].iloc[-1] > df_m30['teeth'].iloc[-1] > df_m30['jaw'].iloc[-1] else "DOWN" if df_m30['lips'].iloc[-1] < df_m30['teeth'].iloc[-1] < df_m30['jaw'].iloc[-1] else "NEUTRAL"
    
    if h1_trend == "NEUTRAL" or h1_trend != m30_trend: return None

    # 2. Market Structure & Liquidity
    choch = detect_choch(df_m5)
    sweep = detect_liquidity_sweep(df_m5)
    
    # 3. Alligator Alignment (M5 Pullback)
    df_m5 = get_alligator(df_m5)
    lips, teeth, jaw = df_m5['lips'].iloc[-1], df_m5['teeth'].iloc[-1], df_m5['jaw'].iloc[-1]
    curr_price = df_m5['close'].iloc[-1]
    
    if h1_trend == "UP":
        # Pullback to teeth-to-lips zone
        if teeth <= curr_price <= lips and (choch == "BULLISH" or sweep == "BULLISH"):
            return "BUY", {"choch": 1 if choch=="BULLISH" else 0, "sweep": 1 if sweep=="BULLISH" else 0, "trend": 1}
    elif h1_trend == "DOWN":
        if lips <= curr_price <= teeth and (choch == "BEARISH" or sweep == "BEARISH"):
            return "SHORT", {"choch": 1 if choch=="BEARISH" else 0, "sweep": 1 if sweep=="BEARISH" else 0, "trend": -1}
            
    return None

def engine_passive(symbol, df_m5):
    """Passive Pattern Engine (Engulfing + Mid-trend Sweeps)."""
    if df_m5.empty: return None
    
    # 1. Sideways Filter (ATR & EMA Slope)
    atr = ta.atr(df_m5['high'], df_m5['low'], df_m5['close'], length=14).iloc[-1]
    ema20 = ta.ema(df_m5['close'], length=20)
    ema_slope = ema20.iloc[-1] - ema20.iloc[-5]
    
    if abs(ema_slope) < (0.1 * atr): return None # Market listless
    
    # 2. Engulfing Patterns
    last = df_m5.iloc[-1]
    prev = df_m5.iloc[-2]
    body_last = abs(last['close'] - last['open'])
    body_prev = abs(prev['close'] - prev['open'])
    
    # Bullish Engulfing
    if last['close'] > last['open'] and prev['close'] < prev['open'] and last['close'] > prev['open'] and last['open'] < prev['close']:
        if body_last >= (body_prev * ENGULFING_RATIO):
            return "BUY", {"pattern": "ENGULFING", "slope": ema_slope}
            
    # Bearish Engulfing
    if last['close'] < last['open'] and prev['close'] > prev['open'] and last['close'] < prev['open'] and last['open'] > prev['high']:
        if body_last >= (body_prev * ENGULFING_RATIO):
            return "SHORT", {"pattern": "ENGULFING", "slope": ema_slope}

    # 3. Mid-trend Sweeps
    sweep = detect_liquidity_sweep(df_m5)
    if sweep == "BULLISH" and ema_slope > 0:
        return "BUY", {"pattern": "MID_SWEEP", "slope": ema_slope}
    if sweep == "BEARISH" and ema_slope < 0:
        return "SHORT", {"pattern": "MID_SWEEP", "slope": ema_slope}
        
    return None

def get_time_bias(symbol):
    """Robust Institutional Pivot (00:00 vs 17:00 EST)."""
    try:
        est_tz = pytz.timezone('US/Eastern')
        rates = mt5.copy_rates_from_pos(symbol, TIMEFRAME_H1, 0, 48)
        if rates is None or len(rates) == 0: return "NEUTRAL"
        
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s').dt.tz_localize('UTC').dt.tz_convert(est_tz)
        
        def get_safe_open(df, target_hour):
            match = df[df['time'].dt.hour == target_hour]
            if not match.empty: return match['open'].iloc[-1]
            earlier = df[df['time'].dt.hour < target_hour]
            return earlier['close'].iloc[-1] if not earlier.empty else df['open'].iloc[0]

        line_1700, line_0000 = get_safe_open(df, 17), get_safe_open(df, 0)
        pivot = (line_1700 + line_0000) / 2
        
        tick = mt5.symbol_info_tick(symbol)
        if not tick: return "NEUTRAL"
        
        buffer = 0.50 if "XAU" in symbol else 0.0005 if "USD" in symbol else 2.0
        if tick.bid > (pivot + buffer): return "SELL_ONLY"
        if tick.bid < (pivot - buffer): return "BUY_ONLY"
        return "NO_TRADE_ZONE"
    except Exception: return "NEUTRAL"

# ==============================================================================
# --- 4. DEFENSIVE SHIELD & V9.0 EXECUTION ENGINE ---
# ==============================================================================

def manage_v9_positions():
    """Manages all active positions across all symbols (Momentum Kill + BE)."""
    try:
        positions = mt5.positions_get(magic=MAGIC_NUMBER)
        if not positions: return
        
        for pos in positions:
            tick = mt5.symbol_info_tick(pos.symbol)
            if not tick: continue
            
            # 1. Break-Even Implementation (+1R)
            risk = abs(pos.price_open - pos.sl)
            if risk > 0:
                profit_dist = (tick.bid - pos.price_open) if pos.type == 0 else (pos.price_open - tick.ask)
                if profit_dist >= risk: # At 1:1 RR
                    if pos.type == 0 and pos.sl < pos.price_open:
                        modify_sl(pos, pos.price_open)
                    elif pos.type == 1 and pos.sl > pos.price_open:
                        modify_sl(pos, pos.price_open)
                        
            # 2. Time Kill (5 mins in red)
            now = datetime.now(timezone.utc).timestamp()
            if (now - pos.time_update) > KILL_SWITCH_SEC and pos.profit < 0:
                close_full_position(pos)

    except Exception as e:
        print(f"❌ [DEFENSE] Error: {e}")

def execute_v9_signal(symbol, signal_type, sl_price, entry_price, engine_name, features):
    """
    V9.0 Split-Position Execution with ML Refinement & DXY Veto.
    """
    # 1. DXY CORRELATION VETO
    dxy_trend = get_dxy_trend()
    if (signal_type == "BUY" and dxy_trend == "UP") or (signal_type == "SHORT" and dxy_trend == "DOWN"):
        print(f"⛔ [VETO] {symbol} trade cancelled by DXY ({dxy_trend}).")
        return False

    # 2. ML Analysis
    prob, tp2_rr = get_ml_prediction(features)
    
    # 2. Calculate Lot Size (1% total risk split into 2)
    total_lots = calculate_lot_size(symbol, entry_price, sl_price, RISK_PER_TRADE_PCT)
    split_lot = round(total_lots / 2, 2)
    if split_lot < mt5.symbol_info(symbol).volume_min: return False
    
    risk_dist = abs(entry_price - sl_price)
    targets = [1.0, tp2_rr]
    
    print(f"🔥 [V9] {signal_type} Signal for {symbol} ({engine_name}). ML Prob: {prob:.2f}")
    
    for i, rr in enumerate(targets):
        tp = entry_price + (risk_dist * rr) if signal_type == "BUY" else entry_price - (risk_dist * rr)
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": split_lot,
            "type": mt5.ORDER_TYPE_BUY if signal_type == "BUY" else mt5.ORDER_TYPE_SELL,
            "price": entry_price,
            "sl": round(sl_price, 2),
            "tp": round(tp, 2),
            "magic": MAGIC_NUMBER,
            "comment": f"V9_{engine_name}_P{i+1}",
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(request)
        if res.retcode == mt5.TRADE_RETCODE_DONE:
            send_telegram(f"✅ {symbol} {signal_type} [P{i+1}] Executed. TP RR: {rr}")
            if i == 0: # Log the signal once using the first ticket
                log_trade_data(symbol, res.order, features, "PENDING")
        else:
            print(f"❌ {symbol} Execution Error: {res.comment}")
            
    return True

def calculate_lot_size(symbol, entry_price, sl_price, risk_pct):
    """V9 Robust lot size calculation."""
    acc = mt5.account_info()
    sym = mt5.symbol_info(symbol)
    if not acc or not sym: return 0.01
    
    risk_usd = acc.equity * (risk_pct / 100)
    # Risk per contract (e.g. 100oz for XAU, 1 unit for Forex)
    risk_per_lot = abs(entry_price - sl_price) * sym.trade_contract_size
    
    if risk_per_lot == 0: return sym.volume_min
    lots = risk_usd / risk_per_lot
    lots = np.floor(lots / sym.volume_step) * sym.volume_step
    return max(sym.volume_min, min(lots, sym.volume_max))

def modify_sl(pos, new_sl):
    request = {"action": mt5.TRADE_ACTION_SLTP, "position": pos.ticket, "symbol": pos.symbol, "sl": round(new_sl, 2), "tp": pos.tp}
    mt5.order_send(request)

def close_full_position(pos):
    tick = mt5.symbol_info_tick(pos.symbol)
    order_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
    price = tick.bid if pos.type == 0 else tick.ask
    request = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume, 
        "position": pos.ticket, "type": order_type, "price": price, "type_filling": mt5.ORDER_FILLING_IOC
    }
    mt5.order_send(request)


def execute_triple_sniper(signal, entry_price, sl_price, comment_tag="Hybrid", ignore_news=False):
    """
    The Ultimate Execution Engine.
    Fires 3 layered trades with built-in Correlation and News filters.
    """
    # 1. GATEKEEPER CHECKS
    if (is_news_active() and not ignore_news) or not is_in_session():
        return False
        
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None: return False
    
    spread = tick.ask - tick.bid
    if spread > MAX_SPREAD:
        print(f"⚠️ [SNIPER] Entry Aborted: Spread {spread:.2f} is too high.")
        return False

    # 2. CORRELATION VETO (DXY)
    dxy_trend = get_dxy_trend()
    if (signal == "BUY" and dxy_trend == "UP") or (signal == "SHORT" and dxy_trend == "DOWN"):
        print(f"⛔ [VETO] Trade Cancelled: DXY Correlation mismatch ({dxy_trend}).")
        return False

    # 3. EXECUTION
    print(f"\n🔥 [SNIPER] {signal} SIGNAL VALIDATED. FIRING 3 POSITIONS...")
    risk_dist = abs(entry_price - sl_price)
    lot_size = calculate_lot_size(SYMBOL, entry_price, sl_price, RISK_PER_TRADE_PCT)
    
    if lot_size < mt5.symbol_info(SYMBOL).volume_min:
        print(f"⚠️ [SNIPER] Calculated lot size {lot_size} is too small. Aborting trade.")
        return False

    for i, rr in enumerate(RR_TARGETS):
        tp = entry_price + (risk_dist * rr) if signal == "BUY" else entry_price - (risk_dist * rr)
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL, 
            "symbol": SYMBOL, 
            "volume": lot_size,
            "type": mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL,
            "price": entry_price,
            "sl": round(sl_price, 2),
            "tp": round(tp, 2),
            "magic": MAGIC_NUMBER,
            "comment": f"{comment_tag} P{i+1}",
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(request)
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"❌ Sniper Part {i+1} Failed: {res.comment}")
            
    return True

# ==============================================================================
# --- 5. MAIN HEARTBEAT LOOP (THE BRAIN) ---
# ==============================================================================

def ensure_connection():
    """
    Checks if MT5 is connected to the broker and re-initializes if disconnected.
    """
    term_info = mt5.terminal_info()
    if term_info is None or not term_info.connected:
        print("\n🔌 [SYSTEM] Connection to MT5 lost! Attempting to reconnect...")
        mt5.shutdown()
        time.sleep(5)
        if mt5.initialize():
            print("✅ [SYSTEM] Successfully reconnected to MT5!")
            return True
        else:
            print("❌ [SYSTEM] Reconnection failed. Retrying in 10s...")
            time.sleep(10)
            return False
    return True

def run_bot():
    """Main V9.0 Heartbeat Loop: Multi-Symbol Scanner."""
    if not mt5.initialize():
        print(f"❌ [SYSTEM] MT5 Initialization failed.")
        return
    
    # Ensure symbols are selected and verified
    for sym in SYMBOLS + [DXY_SYMBOL]:
        if not mt5.symbol_select(sym, True):
            print(f"⚠️ [SYSTEM] Symbol {sym} not available.")
        else:
            print(f"✅ [SYSTEM] {sym} Ready.")

    print("\n" + "="*60)
    print("💎 HYBRID MULTI-SNIPER V9.1 | SELF-EVOLVING ACTIVE")
    print("CORE: MTF ALLIGATOR + ONLINE XGBOOST + TELEGRAM")
    print("="*60 + "\n")

    trades_today = 0
    iteration_counter = 0
    
    try:
        while True:
            iteration_counter += 1
            # 1. CORE CHECKS
            if not ensure_connection(): continue
            manage_v9_positions()
            
            # Periodic Evolution Scan (Approx every 5-10 mins)
            if iteration_counter % 100 == 0:
                update_trade_results()
                retrain_xgboost()
            
            if trades_today >= MAX_SETS_PER_DAY:
                print("\r🛑 [LIMIT] Daily target reached. Resting...", end='', flush=True)
                time.sleep(60)
                continue

            for symbol in SYMBOLS:
                # 2. DATA SCANNING
                df_m5 = get_ohlc(symbol, TIMEFRAME_M5, 100)
                df_m30 = get_ohlc(symbol, TIMEFRAME_M30, 100)
                df_h1 = get_ohlc(symbol, TIMEFRAME_H1, 100)
                tick = mt5.symbol_info_tick(symbol)
                
                if df_m5.empty or tick is None: continue
                
                # 3. CONTEXT & BIAS
                bias = get_time_bias(symbol)
                atr = ta.atr(df_m5['high'], df_m5['low'], df_m5['close'], length=ATR_PERIOD).iloc[-1]
                
                # 4. ENGINE EXECUTION
                # --- Engine V9 MODERATE ---
                mod_signal = engine_moderate(symbol, df_m5, df_m30, df_h1)
                if mod_signal:
                    sig_type, feats = mod_signal
                    if (sig_type == "BUY" and bias != "SELL_ONLY") or (sig_type == "SHORT" and bias != "BUY_ONLY"):
                        sl = tick.bid - (atr * 2) if sig_type == "BUY" else tick.ask + (atr * 2)
                        if execute_v9_signal(symbol, sig_type, sl, tick.bid if sig_type == "BUY" else tick.ask, "MOD", feats):
                            trades_today += 1
                            
                # --- Engine V9 PASSIVE ---
                pass_signal = engine_passive(symbol, df_m5)
                if pass_signal:
                    sig_type, feats = pass_signal
                    if (sig_type == "BUY" and bias != "SELL_ONLY") or (sig_type == "SHORT" and bias != "BUY_ONLY"):
                        sl = df_m5['low'].iloc[-2] if sig_type == "BUY" else df_m5['high'].iloc[-2]
                        if execute_v9_signal(symbol, sig_type, sl, tick.bid if sig_type == "BUY" else tick.ask, "PAS", feats):
                            trades_today += 1

                # 5. DASHBOARD PRINTING
                print(f"\r💓 [SCAN] {symbol} | Bid: {tick.bid:.2f} | Bias: {bias} | Daily: {trades_today}/{MAX_SETS_PER_DAY}".ljust(80), end='', flush=True)
                
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n🛑 Bot Terminated Safely.")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    run_bot()