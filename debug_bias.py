import MetaTrader5 as mt5
import pandas as pd
import pytz
from datetime import datetime, timezone

SYMBOL = "XAUUSDm"
TIMEFRAME_H1 = mt5.TIMEFRAME_H1

def debug_time_bias():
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
        df['time_raw'] = pd.to_datetime(df['time'], unit='s')
        df['time_est'] = df['time_raw'].dt.tz_localize('UTC').dt.tz_convert(est_tz)
        
        print(f"Total candles: {len(df)}")
        print(f"First candle (EST): {df['time_est'].iloc[0]}")
        print(f"Last candle (EST): {df['time_est'].iloc[-1]}")
        
        available_hours = df['time_est'].dt.hour.unique()
        print(f"Available hours (EST): {sorted(available_hours)}")
        
        has_17 = 17 in available_hours
        has_00 = 0 in available_hours
        
        print(f"Has 17:00 EST: {has_17}")
        print(f"Has 00:00 EST: {has_00}")
        
        if not has_17:
            print("❌ MISSING 17:00 EST CANDLE!")
        if not has_00:
            print("❌ MISSING 00:00 EST CANDLE!")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    debug_time_bias()
