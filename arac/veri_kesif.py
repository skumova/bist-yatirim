"""Veri kaynağı keşfi: İş Yatırım (HisseTekil, MaliTablo) ve TradingView sektör alanları."""
import json
import urllib.request

import pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)
from isyatirimhisse import fetch_financials, fetch_stock_data  # noqa: E402

print("=== HisseTekil (THYAO, son 10 gün) ===")
d = fetch_stock_data(["THYAO", "GARAN"], start_date="01-12-2026")
print(list(d.columns)); print(d.tail(4).T)

print("\n=== MaliTablo (THYAO 2024-2026) ===")
f = fetch_financials("THYAO", start_year=2024, end_year=2026)
print(f.shape, list(f.columns)[:20]); print(f.iloc[:60, :4].to_string())

print("\n=== MaliTablo banka (GARAN, grup 3 UFRS_K) ===")
try:
    g = fetch_financials("GARAN", start_year=2025, end_year=2026, financial_group="3")
    print(g.shape); print(g.iloc[:25, :4].to_string())
except Exception as e:
    print("hata", e)

print("\n=== TradingView sektör/temel alanları ===")
kol = ["name", "sector", "industry", "market_cap_basic", "price_earnings_ttm", "price_book_fq",
       "return_on_equity", "earnings_per_share_diluted_ttm", "total_revenue_yoy_growth_ttm"]
govde = {"markets": ["turkey"], "columns": kol, "range": [0, 5],
         "filter": [{"left": "type", "operation": "equal", "right": "stock"}],
         "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}}
req = urllib.request.Request("https://scanner.tradingview.com/turkey/scan", data=json.dumps(govde).encode(),
                             headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
print(json.dumps(json.loads(urllib.request.urlopen(req, timeout=30).read()), ensure_ascii=False)[:1500])
