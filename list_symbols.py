import MetaTrader5 as mt5

if not mt5.initialize():
    print(f"Failed to initialize: {mt5.last_error()}")
    exit()

symbols = mt5.symbols_get()
search_terms = ["DXY", "USDX", "DOLLAR", "INDEX"]
matches = [s.name for s in symbols if any(term in s.name.upper() for term in search_terms)]

print(f"Total symbols found: {len(matches)}")
for m in matches:
    info = mt5.symbol_info(m)
    print(f"{m}: visible={info.visible if info else 'N/A'}")

mt5.shutdown()
