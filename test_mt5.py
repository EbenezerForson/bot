import MetaTrader5 as mt5
import sys

print("🚀 Testing MT5 Connection...")
if not mt5.initialize():
    print(f"❌ mt5.initialize() failed: {mt5.last_error()}")
    sys.exit(1)

print("✅ mt5.initialize() successful!")
term_info = mt5.terminal_info()
if term_info is None:
    print("❌ mt5.terminal_info() returned None")
else:
    print(f"✅ Connected: {term_info.connected}")
    print(f"✅ Terminal: {term_info.name}")
    # print(f"✅ Terminal: {term_info.name} version {term_info.version}")

print("📊 Fetching symbol info...")
symbol = "XAUUSD"
info = mt5.symbol_info(symbol)
if info is None:
    print(f"❌ Symbol {symbol} not found")
else:
    print(f"✅ Symbol {symbol} found. Bid: {info.bid}")

print("📈 Fetching rates...")
rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 10)
if rates is None:
    print(f"❌ copy_rates_from_pos() failed: {mt5.last_error()}")
else:
    print(f"✅ Successfully fetched {len(rates)} rates")

mt5.shutdown()
print("👋 Done.")
