import MetaTrader5 as mt5
import pandas as pd
import pytz
from datetime import datetime, timezone

SYMBOL = "XAUUSDm"
TIMEFRAME_H1 = mt5.TIMEFRAME_H1

def verify_time_bias():
    if not mt5.initialize():
        print("MT5 initialization failed")
        return

    try:
        est_tz = pytz.timezone('US/Eastern')
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME_H1, 0, 48)
        
        if rates is None or len(rates) == 0:
            print("No rates returned")
            return
            
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s').dt.tz_localize('UTC').dt.tz_convert(est_tz)
        
        def get_safe_open(df, target_hour):
            match = df[df['time'].dt.hour == target_hour]
            if not match.empty:
                print(f"✅ Found exact match for {target_hour}:00 EST")
                return match['open'].iloc[-1]
            
            earlier = df[df['time'].dt.hour < target_hour]
            if not earlier.empty:
                print(f"⚠️ Missing {target_hour}:00 EST. Falling back to earlier candle: {earlier['time'].iloc[-1].hour}:00 EST")
                return earlier['close'].iloc[-1]
            
            print(f"🚨 Everything missing for {target_hour}:00 EST. Falling back to earliest candle.")
            return df['open'].iloc[0]

        line_1700 = get_safe_open(df, 17)
        line_0000 = get_safe_open(df, 0)
        
        pivot_point = (line_1700 + line_0000) / 2
        print(f"Line 1700: {line_1700}")
        print(f"Line 0000: {line_0000}")
        print(f"Calculated Pivot: {pivot_point}")

        tick = mt5.symbol_info_tick(SYMBOL)
        if tick:
            current_price = tick.bid
            buffer = 0.50
            if current_price > (pivot_point + buffer):
                bias = "SELL_ONLY"
            elif current_price < (pivot_point - buffer):
                bias = "BUY_ONLY"
            else:
                bias = "NO_TRADE_ZONE"
            print(f"Current Price: {current_price} | Bias: {bias}")

    except Exception as e:
        print(f"❌ Verification failed with error: {e}")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    verify_time_bias()
