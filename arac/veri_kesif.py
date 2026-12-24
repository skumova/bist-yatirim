"""Veri kaynağı keşfi #2: İş Yatırım MaliTablo (uzun zaman aşımı) + TradingView temel/sektör alanları."""
import json
import time
import urllib.request

import pandas as pd
import requests

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

print("=== TradingView temel/sektör alanları ===")
kol = ["name", "sector", "industry", "market_cap_basic", "price_earnings_ttm", "price_book_fq",
       "return_on_equity", "net_margin", "debt_to_equity", "total_revenue_yoy_growth_ttm",
       "earnings_per_share_diluted_yoy_growth_ttm", "dividends_yield_current", "float_shares_percent_current"]
govde = {"markets": ["turkey"], "columns": kol, "range": [0, 6],
         "filter": [{"left": "type", "operation": "equal", "right": "stock"}],
         "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}}
try:
    req = urllib.request.Request("https://scanner.tradingview.com/turkey/scan", data=json.dumps(govde).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    r = json.loads(urllib.request.urlopen(req, timeout=30).read())
    print("toplam:", r.get("totalCount"))
    for x in r["data"]:
        print(dict(zip(kol, x["d"])))
except Exception as e:
    print("TV hata:", e)

URL = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"
def mali(kod, grup, yil):
    p = {"companyCode": kod, "exchange": "TRY", "financialGroup": grup,
         "year1": yil, "period1": 3, "year2": yil, "period2": 6, "year3": yil, "period3": 9, "year4": yil, "period4": 12}
    for deneme in range(3):
        try:
            t0 = time.time()
            r = requests.get(URL, params=p, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            print(f"  {kod} {grup} {yil}: HTTP {r.status_code} {time.time()-t0:.1f}s, {len(r.content)} bayt")
            return r.json().get("value") or []
        except Exception as e:
            print(f"  {kod} {grup} {yil}: deneme {deneme+1} hata {e}")
            time.sleep(3)
    return []

print("\n=== MaliTablo ===")
for kod, grup in [("THYAO", "XI_29"), ("THYAO", "UFRS"), ("ASELS", "XI_29"), ("GARAN", "UFRS_K")]:
    v = mali(kod, grup, 2025)
    if v:
        df = pd.DataFrame(v)
        print(kod, grup, df.shape, list(df.columns))
        print(df.iloc[:70, :6].to_string())
        break_after = True
