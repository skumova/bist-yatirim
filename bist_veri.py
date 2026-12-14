"""
BIST veri katmanı — evren, günlük OHLCV ve ortak göstergeler.

  * Evren   : TradingView tarayıcısı (yalnız BIST hisse senetleri)
  * OHLCV   : tvDatafeed (skumova/tvdatafeed fork'u), exchange="BIST", günlük
  * Likidite: canlıda 10g ort. TL hacmi >= 30M; backtest'te point-in-time kesitsel maske
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Config:
    interval: str = "1d"
    n_bars: int = 750              # ~3 yıl günlük bar
    min_fiyat: float = 1.0         # kuruş hisse elemesi
    min_likit_mtl: float = 30.0    # 10g ort. hacim*fiyat >= 30M TL
    universe_limit: int = 2000
    atr_len: int = 14
    gate: float = 60.0             # BANKER teknik-ucuzluk eşiği (0-100)


CFG = Config()

# Hisse senedi olmayan, ama TradingView'da "stock" tipinde görünen BIST kodları
HISSE_DISI = {"ALTIN", "GMSTR", "GLDTR", "USDTR", "GLDTRF", "ALTINS1", "ZPLIB", "ZPX30", "ZELOT",
              "ZRE20", "ZPBDL", "ZGOLD", "ZSR25", "Z30EA", "Z30KE", "Z30KP"}


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    hl = (df["high"] - df["low"]).replace(0, np.nan)
    # Sıfır-aralıklı bar (tavan/taban kilidi) -> çarpan 0 (standart tanım). Eskiden NaN kalıyor
    # ve rolling toplamı 20 bar boyunca NaN yapıp o hissede sinyali sessizce kapatıyordu.
    mfm = (((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl).fillna(0.0)
    mfv = mfm * df["volume"]
    return mfv.rolling(n).sum() / df["volume"].rolling(n).sum()


def bb_percent_b(s: pd.Series, n: int = 20, k: int = 2) -> pd.Series:
    m = s.rolling(n).mean()
    sd = s.rolling(n).std()
    return (s - (m - k * sd)) / ((2 * k * sd).replace(0, np.nan))


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hh = df["high"].rolling(n).max()
    ll = df["low"].rolling(n).min()
    return -100 * (hh - df["close"]) / (hh - ll).replace(0, np.nan)


def _ramp(x: pd.Series, lo: float, hi: float) -> pd.Series:
    return ((x - lo) / (hi - lo)).clip(0, 1) * 100


def tech_cheapness(df: pd.DataFrame) -> pd.Series:
    """0-100 teknik ucuzluk (yüksek = daha dövülmüş). Backtest ile birebir ağırlıklar."""
    c = df["close"]
    r = rsi(c, 14)
    hi52 = df["high"].rolling(252, min_periods=60).max()
    lo52 = df["low"].rolling(252, min_periods=60).min()
    pos = (c - lo52) / (hi52 - lo52).replace(0, np.nan)
    dd = (hi52 - c) / hi52.replace(0, np.nan)
    pctb = bb_percent_b(c)
    ema200 = ema(c, 200)
    dev = (c - ema200) / ema200
    wr = williams_r(df, 14)
    rslow = rsi(c, 70)
    return (0.28 * _ramp(pos, 0.85, 0.05) + 0.20 * _ramp(r, 50, 15)
            + 0.12 * _ramp(rslow, 55, 25) + 0.15 * _ramp(dd, 0.10, 0.60)
            + 0.10 * _ramp(pctb, 0.50, -0.05) + 0.10 * _ramp(-dev, 0.0, 0.25)
            + 0.05 * _ramp(-wr, 20, 85))




def bist_evren_tablosu(kolonlar: list[str], limit: int) -> pd.DataFrame:
    """BIST hisse evreni (TradingView tarayıcısı).

    `tradingview-screener` paketi kuruluysa onu kullanır; yoksa (paket PyPI'dan
    kaldırıldı) aynı TradingView tarayıcı uç noktasını doğrudan HTTP ile çağırır.
    """
    try:
        from tradingview_screener import Query  # noqa: PLC0415
        from tradingview_screener import col  # noqa: PLC0415
        _, df = (Query().set_markets("turkey").select(*kolonlar)
                 .where(col("type") == "stock", col("exchange") == "BIST")
                 .limit(limit).get_scanner_data())
        return df
    except ImportError:
        pass
    import json  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    govde = {"markets": ["turkey"], "symbols": {"query": {"types": []}, "tickers": []},
             "options": {"lang": "en"}, "columns": list(kolonlar),
             # yalnız BIST hisse senetleri (varant, fon, sertifika evrene girmesin)
             "filter": [{"left": "type", "operation": "equal", "right": "stock"},
                        {"left": "exchange", "operation": "equal", "right": "BIST"}],
             "sort": {"sortBy": "volume", "sortOrder": "desc"}, "range": [0, int(limit)]}
    istek = urllib.request.Request(
        "https://scanner.tradingview.com/turkey/scan",
        data=json.dumps(govde).encode(), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0",
                 "Origin": "https://www.tradingview.com",
                 "Referer": "https://www.tradingview.com/"})
    with urllib.request.urlopen(istek, timeout=30) as yanit:
        veri = json.loads(yanit.read().decode())
    satirlar = [{"ticker": r.get("s"), **dict(zip(kolonlar, r.get("d", [])))}
                for r in veri.get("data") or []]
    df = pd.DataFrame(satirlar, columns=["ticker", *kolonlar])
    for k in kolonlar:
        if k not in ("name", "sector", "industry", "description", "type", "exchange"):
            df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def veri_getir(semboller: list[str] | None = None,
               likit_filtre: bool = True) -> dict[str, pd.DataFrame]:
    """Canlı BIST verisi. tvDatafeed gerektirir (Colab/yerel). Burada import-korumalı.
    likit_filtre=False: BUGÜNKÜ likiditeye göre eleme yapma (backtest'te bugünün likit
    hisseleriyle geçmişi sınamak hayatta-kalan yanlılığıdır; yerine likidite_maskesi kullan)."""
    from tvDatafeed import TvDatafeed, Interval  # noqa: PLC0415
    tv = TvDatafeed()
    aralik = {"1d": Interval.in_daily, "1W": Interval.in_weekly}[CFG.interval]
    if semboller is None:
        df = bist_evren_tablosu(["name", "close", "volume", "average_volume_10d_calc"],
                                CFG.universe_limit)
        df = df.dropna(subset=["name"]).copy()
        df["likit_mTL"] = df["close"] * df["average_volume_10d_calc"] / 1e6
        if likit_filtre:
            df = df[(df["close"] >= CFG.min_fiyat) & (df["likit_mTL"] >= CFG.min_likit_mtl)]
        # Hisse senedi olmayan BIST enstrümanları (sertifika / ETF) evrene girmesin
        df = df[~df["name"].astype(str).str.upper().isin(HISSE_DISI)]
        semboller = sorted(df["name"].astype(str).unique())
    veri, hata = {}, 0
    for k, s in enumerate(semboller, 1):
        if k % 50 == 0:
            print(f"  {k}/{len(semboller)} indirildi ({len(veri)} ok)")
        try:
            d = tv.get_hist(s, exchange="BIST", interval=aralik, n_bars=CFG.n_bars)
            if d is not None and len(d) >= 150:
                veri[s] = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        except Exception:
            hata += 1
    print(f"İndirildi: {len(veri)} hisse ({hata} hata)")
    return veri


def likidite_maskesi(veri: dict[str, pd.DataFrame], oran: float | None = None,
                     pencere: int = 10) -> dict[str, pd.Series]:
    """Point-in-time likidite: her gün, o günkü 10g ort. TL hacmine göre kesitsel ilk `oran`
    dilimindeki hisseler işlem yapılabilir sayılır. Nominal TL eşiği (30M) enflasyonda
    geçmişe uygulanamaz; kesitsel sıra enflasyondan bağımsızdır.
    oran=None -> bugün min_likit_mtl eşiğini geçenlerin payı (canlı filtreyle aynı sıkılık)."""
    ciro = pd.DataFrame({s: (d["close"] * d["volume"]).rolling(pencere, min_periods=pencere).mean()
                         for s, d in veri.items()})
    if oran is None:
        son = ciro.ffill().iloc[-1] / 1e6
        oran = float((son >= CFG.min_likit_mtl).mean()) if son.notna().any() else 0.5
        oran = min(max(oran, 0.05), 1.0)
    sira = ciro.rank(axis=1, pct=True)
    fiyat = pd.DataFrame({s: d["close"] for s, d in veri.items()})
    maske = (sira >= 1 - oran) & (fiyat >= CFG.min_fiyat)
    return {s: maske[s] for s in veri}
