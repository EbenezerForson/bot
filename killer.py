import MetaTrader5 as mt5
import pandas as pd
import pandas_ta as ta
import time
from datetime import datetime
import pytz

# --- CONFIGURATION ---
SYMBOL = "XAUUSD"
EMA_PERIOD = 200        # The "Direction" filter from the video
TIMEFRAME_15M = mt5.TIMEFRAME_M15
TIMEFRAME_1M = mt5.TIMEFRAME_M1
LOT_SIZE = 0.01         # Start small for Gold!
RR_RATIO = 3.0          # Minimum 3:1 as requested
MAGIC_NUMBER = 888888

# Session Filter (UTC) - Best for Gold Volatility
START_HOUR = 13  # NY Pre-market
END_HOUR = 21    # NY Close

def initialize_mt5():
    if not mt5.initialize():
        print("MT5 Initialization Failed")
        quit()
    # Ensure Symbol is in MarketWatch
    selected = mt5.symbol_select(SYMBOL, True)
    if not selected:
        print(f"Failed to select {SYMBOL}")
        mt5.shutdown()
        quit()

def get_ohlc(symbol, timeframe, count):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    return df

def place_order(symbol, side, price, sl, tp):
    # Determine filling mode for your broker
    filling_type = mt5.ORDER_FILLING_IOC 
    
    order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": LOT_SIZE,
        "type": order_type,
        "price": price,
        "sl": round(sl, 2),
        "tp": round(tp, 2),
        "magic": MAGIC_NUMBER,
        "comment": "Mulham Gold Scalper",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_type,
    }
    result = mt5.order_send(request)
    return result

def run_gold_bot():
    active_setup = None
    print(f"--- Gold Scalper Active on {SYMBOL} ---")

    while True:
        # 1. Session Filter
        now_utc = datetime.now(pytz.utc)
        if not (START_HOUR <= now_utc.hour < END_HOUR):
            active_setup = None
            time.sleep(60)
            continue

        # 2. 15m Strategy Logic
        # Increase count to 300 to ensure 200 EMA has enough data to calculate
        df_15 = get_ohlc(SYMBOL, TIMEFRAME_15M, 300) 
        if df_15.empty: 
            time.sleep(10)
            continue
        
        
        
        # Calculate EMA
        df_15['ema'] = ta.ema(df_15['close'], length=EMA_PERIOD)
        
        # --- CRITICAL FIX: Drop rows where EMA is NaN ---
        df_15 = df_15.dropna(subset=['ema'])
        
        if len(df_15) < 2:
            print("Waiting for more data to calculate EMA...")
            time.sleep(30)
            continue

        setup_candle = df_15.iloc[-2]
        # Lookback needs to be relative to the new filtered dataframe
        lookback_high = df_15['high'].iloc[-12:-2].max()
        lookback_low = df_15['low'].iloc[-12:-2].min()

        # The comparison will now work because setup_candle['ema'] is guaranteed to be a float
        if active_setup is None:
            # Short Setup (Below EMA)
            if setup_candle['close'] < setup_candle['ema']:
                if setup_candle['high'] > lookback_high and setup_candle['close'] < lookback_high:
                    active_setup = {
                        'side': 'SHORT',
                        'upper': setup_candle['high'],
                        'lower': setup_candle['close']
                    }
                    print(f"[{now_utc.strftime('%H:%M')}] 15m SHORT Setup Detected.")

            # Long Setup (Above EMA)
            elif setup_candle['close'] > setup_candle['ema']:
                if setup_candle['low'] < lookback_low and setup_candle['close'] > lookback_low:
                    active_setup = {
                        'side': 'BUY',
                        'upper': setup_candle['close'],
                        'lower': setup_candle['low']
                    }
                    print(f"[{now_utc.strftime('%H:%M')}] 15m BUY Setup Detected.")

        # 3. 1m Execution ("The Sniper Entry")
        if active_setup:
            df_1 = get_ohlc(SYMBOL, TIMEFRAME_1M, 3)
            if df_1.empty: continue
            curr_1m_close = df_1.iloc[-1]['close']

            if active_setup['side'] == 'SHORT':
                # Entry: 1m candle closes BELOW the 15m body close
                if curr_1m_close < active_setup['lower']:
                    tick = mt5.symbol_info_tick(SYMBOL)
                    entry = tick.bid
                    sl = active_setup['upper'] + 0.30 # 30 cent buffer for Gold
                    tp = entry - (sl - entry) * RR_RATIO
                    res = place_order(SYMBOL, "SELL", entry, sl, tp)
                    print(f"SELL EXECUTED: {res.comment if res else 'Error'}")
                    active_setup = None
                
                # Invalidation: Price breaks above the 15m wick before entry
                elif curr_1m_close > active_setup['upper']:
                    active_setup = None

            elif active_setup['side'] == 'BUY':
                # Entry: 1m candle closes ABOVE the 15m body close
                if curr_1m_close > active_setup['upper']:
                    tick = mt5.symbol_info_tick(SYMBOL)
                    entry = tick.ask
                    sl = active_setup['lower'] - 0.30
                    tp = entry + (entry - sl) * RR_RATIO
                    res = place_order(SYMBOL, "BUY", entry, sl, tp)
                    print(f"BUY EXECUTED: {res.comment if res else 'Error'}")
                    active_setup = None
                
                elif curr_1m_close < active_setup['lower']:
                    active_setup = None

        time.sleep(1) # High frequency check for the 1m close

if __name__ == "__main__":
    initialize_mt5()
    try:
        run_gold_bot()
    except KeyboardInterrupt:
        mt5.shutdown()