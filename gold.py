import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone

# --- 1. SETTINGS ---
SYMBOL = "XAUUSD"
MAGIC_NUMBER = 998877
RISK_PER_TRADE_PCT = 0.5  # 0.5% for safety during Fed volatility
RVOL_THRESHOLD = 2.0      # 2x Average Volume
SNIPER_COUNT = 5          
SNIPER_SPACING = 30       
KILL_SWITCH_SEC = 60      

# --- 2. CORE FUNCTIONS ---
def get_h1_trend():
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 20)
    if rates is None: return "NEUTRAL"
    df = pd.DataFrame(rates)
    ema9 = df['close'].ewm(span=9).mean().iloc[-1]
    ema21 = df['close'].ewm(span=21).mean().iloc[-1]
    return "UP" if ema9 > ema21 else "DOWN"

def manage_defense():
    """Handles Kill-Switch, Partial Profits, and Trailing."""
    positions = mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER)
    if not positions: return
    now = datetime.now(timezone.utc).timestamp()
    tick = mt5.symbol_info_tick(SYMBOL)
    point = mt5.symbol_info(SYMBOL).point

    for pos in positions:
        # A. 60-Sec Kill Switch
        if (now - pos.time_update) > KILL_SWITCH_SEC and pos.profit < 0.20:
            mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL, "volume": pos.volume, "position": pos.ticket, "type": mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY, "price": tick.bid if pos.type == 0 else tick.ask, "type_filling": mt5.ORDER_FILLING_IOC})
            continue
        
        # B. Partial Profit (1:1) & Trailing Stop logic
        pips = (tick.bid - pos.price_open) / point if pos.type == 0 else (pos.price_open - tick.ask) / point
        risk_pips = abs(pos.price_open - pos.sl) / point
        if pips >= risk_pips and pos.volume > 0.01:
            # Bank half and set SL to Break-Even
            mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL, "volume": 0.01, "position": pos.ticket, "type": mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY, "price": tick.bid if pos.type == 0 else tick.ask, "type_filling": mt5.ORDER_FILLING_IOC})
            mt5.order_send({"action": mt5.TRADE_ACTION_SLTP, "position": pos.ticket, "sl": round(pos.price_open, 2)})

def execute_sniper(signal, atr, lots):
    tick = mt5.symbol_info_tick(SYMBOL)
    base = tick.ask if signal == "BUY" else tick.bid
    point = mt5.symbol_info(SYMBOL).point
    for i in range(SNIPER_COUNT):
        is_mkt = (i == 0)
        entry = base + (i * SNIPER_SPACING * point) if signal == "BUY" else base - (i * SNIPER_SPACING * point)
        sl = entry - (atr * 1.5) if signal == "BUY" else entry + (atr * 1.5)
        tp = entry + (atr * 6.0) if signal == "BUY" else entry - (atr * 6.0)
        req = {
            "action": mt5.TRADE_ACTION_DEAL if is_mkt else mt5.TRADE_ACTION_PENDING,
            "symbol": SYMBOL, "volume": lots, "price": entry, "sl": round(sl, 2), "tp": round(tp, 2),
            "magic": MAGIC_NUMBER, "type": mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL,
            "type_filling": mt5.ORDER_FILLING_IOC if is_mkt else mt5.ORDER_FILLING_RETURN,
        }
        if not is_mkt: req["type"] = mt5.ORDER_TYPE_BUY_STOP if signal == "BUY" else mt5.ORDER_TYPE_SELL_STOP
        mt5.order_send(req)

# --- 3. THE HEARTBEAT LOOP ---
if __name__ == "__main__":
    mt5.initialize()
    print("💎 V7 SNIPER ONLINE | H1 TREND + RVOL + KILL-SWITCH")
    try:
        while True:
            manage_defense()
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 50)
            tick = mt5.symbol_info_tick(SYMBOL)
            
            if rates is not None and tick is not None:
                df = pd.DataFrame(rates)
                h_trend = get_h1_trend()
                avg_vol = df['tick_volume'].rolling(20).mean().iloc[-1]
                rvol = df['tick_volume'].iloc[-1] / avg_vol
                
                # Live Display
                print(f"\r💓 [LIVE] {tick.bid:.2f} | H1: {h_trend} | RVOL: {rvol:.2f}/{RVOL_THRESHOLD} ", end='', flush=True)

                # Signal Check
                ema21 = df['close'].ewm(span=21).mean().iloc[-1]
                atr = (df['high'] - df['low']).rolling(14).mean().iloc[-1]
                
                if not mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER) and rvol > RVOL_THRESHOLD:
                    if h_trend == "UP" and tick.ask > ema21:
                        execute_sniper("BUY", atr, 0.01)
                    elif h_trend == "DOWN" and tick.bid < ema21:
                        execute_sniper("SELL", atr, 0.01)
            time.sleep(1)
    except KeyboardInterrupt: print("\nOFF.")
    finally: mt5.shutdown()