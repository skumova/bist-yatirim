"""
BALİNA MOTORU — büyük paranın (yabancı / BlackRock) izini süren, kendini sınayan katman
======================================================================================

Aladdin'i tahmin etmeye çalışmaz. Üç soruyu cevaplar:

1) REJİM  — Yabancı para Türkiye'ye giriyor mu, çıkıyor mu?  (-4..+4 → RİSK-ON / NÖTR / RİSK-OFF)
   * XU100'ün DOLAR bazlı trendi (50g ort. üstü ve yükselen)
   * XU100(USD)'nin gelişen piyasalara (EEM) göre 20 günlük göreli gücü
   * BlackRock iShares MSCI Turkey ETF'inde (TUR) para akışı (CMF20)
   * Kur stresi: USDTRY 20g volatilitesinin 1 yıllık z-skoru
2) BİRİKİM — Hangi hissede sessiz, büyük alım izi var?  (0-100 skor, ağırlıklar öğrenilir)
   cmf · obv · sessiz birikim · balina günleri · dağıtım günleri (ceza) · 60g göreli güç · MA50
3) BLACKROCK SEPETİ — TUR ETF'in BIST sepeti ve pay sayısı her gün kaydedilir
   (ağırlık değişimi + ETF'e giren/çıkan dolar).

KENDİNİ GELİŞTİRME (onaylı)
---------------------------
* Her gün en yüksek skorlu hisseler `data/balina/tahminler.csv`'ye yazılır; 20 işlem günü
  sonra gerçekleşen getiri XU100'e karşı ölçülür (canlı karne — geçmişe bakılarak süslenemez).
* Haftalık öğrenme: her bileşenin kesitsel bilgi katsayısı (Spearman IC, 20g ileri getiri)
  point-in-time likidite maskesiyle, örtüşmeyen dönemlerde hesaplanır. Yeni ağırlıklar
  WALK-FORWARD sınanır (her dönem yalnızca ondan ÖNCEKİ verilerden öğrenilmiş ağırlıkla).
  Uyarlanan şema sabit ağırlıkları anlamlı biçimde (eşleştirilmiş t ≥ 1,5, ≥ 24 dönem)
  geçerse `data/balina/agirliklar_oneri.json` yazılır ve iş akışı bir Pull Request açar.
  CANLI AĞIRLIKLAR YALNIZCA SEN PR'I BİRLEŞTİRİNCE DEĞİŞİR.

Kullanım:
  python balina_motoru.py --selftest
  python balina_motoru.py --gunluk  --rapor balina.md     # veri topla + rejim + skorlar
  python balina_motoru.py --haftalik --rapor balina.md    # + karne + öğrenme + rapor
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

KLASOR = os.path.join("data", "balina")
AGIRLIK = os.path.join(KLASOR, "agirliklar.json")
ONERI = os.path.join(KLASOR, "agirliklar_oneri.json")
TAHMIN = os.path.join(KLASOR, "tahminler.csv")
REJIM_GECMIS = os.path.join(KLASOR, "rejim_gecmisi.csv")
TUR_PAY = os.path.join(KLASOR, "tur_pay.csv")
TUR_AGIRLIK = os.path.join(KLASOR, "tur_agirlik.csv")
OGRENME = os.path.join(KLASOR, "ogrenme_gecmisi.csv")

UFUK = 20            # ileri getiri ufku (işlem günü)
TOP_N = 15           # günlük kaydedilen / raporlanan hisse sayısı
MIN_SKOR = 60.0      # listeye girmek için en düşük skor
TUR_URLLER = [
    "https://www.ishares.com/us/products/239606/ishares-msci-turkey-etf/"
    "1467271812596.ajax?fileType=csv&fileName=TUR_holdings&dataType=fund",
    "https://www.ishares.com/us/products/239606/fund/"
    "1467271812596.ajax?fileType=csv&fileName=TUR_holdings&dataType=fund",
]

BILESENLER = ["cmf", "obv", "sessiz", "balina", "dagitim", "rs60", "ma50"]
VARSAYILAN_W = {"cmf": 0.25, "obv": 0.15, "sessiz": 0.10, "balina": 0.15,
                "dagitim": 0.15, "rs60": 0.15, "ma50": 0.05}
# her bileşenin alabileceği en küçük / en büyük değer (0-100 ölçeklemesi için)
ALT = {"cmf": -1, "obv": -1, "sessiz": 0, "balina": 0, "dagitim": -1, "rs60": -1, "ma50": 0}
UST = {"cmf": 1, "obv": 1, "sessiz": 1, "balina": 1, "dagitim": 0, "rs60": 1, "ma50": 1}


# =============================================================== göstergeler
def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def clv(df):
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return (((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng).fillna(0)


def cmf(df, n=20):
    mfv = clv(df) * df["volume"]
    return mfv.rolling(n).sum() / df["volume"].rolling(n).sum().replace(0, np.nan)


def obv(df):
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def egim(s, n):
    """n günlük doğrusal eğim, seviyenin ortalama mutlak değerine bölünmüş."""
    x = np.arange(n) - (n - 1) / 2
    den = (x ** 2).sum()
    sl = s.rolling(n).apply(lambda w: (x * (w - w.mean())).sum() / den, raw=True)
    return sl * n / s.abs().rolling(n).mean().replace(0, np.nan)


# =============================================================== 1) REJİM
def rejim_tablosu(xu100, usdtry, eem, tur):
    idx = xu100.index
    u = usdtry["close"].reindex(idx).ffill()
    xu_usd = xu100["close"] / u
    e = eem["close"].reindex(idx).ffill()
    t = tur.reindex(idx).ffill()
    r = pd.DataFrame(index=idx)
    r["xu100_usd"] = xu_usd
    ma50 = sma(xu_usd, 50)
    r["s_trend"] = np.where((xu_usd > ma50) & (ma50.diff(10) > 0), 1,
                            np.where((xu_usd < ma50) & (ma50.diff(10) < 0), -1, 0))
    rs20 = (xu_usd / e).pct_change(20)
    r["goreli_20g"] = rs20
    r["s_goreli"] = np.where(rs20 > 0.02, 1, np.where(rs20 < -0.02, -1, 0))
    tc = cmf(t, 20)
    r["tur_cmf"] = tc
    r["s_tur_akis"] = np.where(tc > 0.05, 1, np.where(tc < -0.05, -1, 0))
    vol = np.log(u).diff().rolling(20).std()
    z = (vol - vol.rolling(250, min_periods=120).mean()) / vol.rolling(250, min_periods=120).std()
    r["kur_stres_z"] = z
    r["s_kur"] = np.where(z > 1.5, -1, np.where(z < 0, 1, 0))
    r["skor"] = r[["s_trend", "s_goreli", "s_tur_akis", "s_kur"]].sum(axis=1)
    r["rejim"] = np.select([r["skor"] >= 2, r["skor"] <= -2], ["RİSK-ON", "RİSK-OFF"], "NÖTR")
    return r


def rejim_dogrula(r, ufuk=UFUK):
    """Rejim, XU100'ün (USD) sonraki 'ufuk' gün getirisini ayırt ediyor mu? (örtüşmesiz)"""
    fwd = r["xu100_usd"].shift(-ufuk) / r["xu100_usd"] - 1
    d = pd.DataFrame({"rejim": r["rejim"], "fwd": fwd}).dropna().iloc[::ufuk]
    return d.groupby("rejim")["fwd"].agg(
        ornek="count", ort_getiri="mean", pozitif_oran=lambda x: (x > 0).mean())


# =============================================================== 2) BİRİKİM
def bilesenler(df, endeks_close):
    """Hisse başına günlük bileşenler (her biri [ALT, UST] aralığında) + yardımcı kolonlar."""
    c = df["close"]
    k = pd.DataFrame(index=df.index)
    k["cmf"] = np.clip(cmf(df, 20) / 0.25, -1, 1)
    ob = obv(df)
    oe = egim(ob - ob.rolling(60, min_periods=20).min() + 1, 20)
    k["obv"] = np.clip(oe / 0.5, -1, 1)
    f20 = c.pct_change(20)
    k["sessiz"] = ((oe > 0.10) & (f20.abs() < 0.08)).astype(float)
    vavg = df["volume"].rolling(50, min_periods=20).mean()
    yuksek_hacim = df["volume"] > 1.8 * vavg
    bg = (yuksek_hacim & (c > df["open"]) & (clv(df) > 0.4)).astype(int).rolling(10).sum()
    dg = (yuksek_hacim & (c < df["open"]) & (clv(df) < -0.4)).astype(int).rolling(10).sum()
    k["balina"] = np.clip(bg, 0, 3) / 3
    k["dagitim"] = -np.clip(dg, 0, 3) / 3
    e = endeks_close.reindex(df.index).ffill()
    k["rs60"] = np.clip((c / e).pct_change(60) / 0.20, -1, 1)
    k["ma50"] = (c > sma(c, 50)).astype(float)
    k.loc[sma(c, 50).isna(), "ma50"] = np.nan
    # yardımcı
    k["_close"] = c
    k["_atr"] = atr(df, 14)
    k["_tl_hacim"] = (c * df["volume"]).rolling(20).mean()
    return k


def agirlik_oku(yol=AGIRLIK):
    try:
        with open(yol, encoding="utf-8") as f:
            w = json.load(f)["agirliklar"]
        w = {b: max(float(w.get(b, 0)), 0.0) for b in BILESENLER}
        if sum(w.values()) > 0:
            return w
    except Exception:
        pass
    return dict(VARSAYILAN_W)


def skor(k, w):
    """0-100 birikim skoru."""
    toplam = sum(w.values()) or 1.0
    w = {b: v / toplam for b, v in w.items()}
    ham = sum(w[b] * k[b] for b in BILESENLER)
    lo = sum(w[b] * ALT[b] for b in BILESENLER)
    hi = sum(w[b] * UST[b] for b in BILESENLER)
    return ((ham - lo) / (hi - lo) * 100).clip(0, 100)


# =============================================================== 3) ÖĞRENME
def panel(bil, maske, endeks_close, ufuk=UFUK, isinma=120):
    """Uzun panel: tarih, hisse, bileşenler, ileri getiri (endekse göre fazla)."""
    e = endeks_close
    ef = e.shift(-ufuk) / e - 1
    parcalar = []
    for s, k in bil.items():
        d = k[BILESENLER].copy()
        d["fwd"] = k["_close"].shift(-ufuk) / k["_close"] - 1 - ef.reindex(k.index)
        d["likit"] = maske[s].reindex(k.index).fillna(False) if maske is not None else True
        d = d.iloc[isinma:]
        d = d[d["likit"].astype(bool)].dropna()
        d["hisse"] = s
        parcalar.append(d.drop(columns="likit"))
    if not parcalar:
        return pd.DataFrame()
    p = pd.concat(parcalar)
    p.index.name = "tarih"
    return p


def donem_ozeti(p, ufuk=UFUK, min_kesit=20):
    """Örtüşmeyen tarihlerde: bileşen IC'leri (Spearman) ve tarihe göre gruplanmış panel."""
    tarihler = sorted(p.index.unique())
    secili = tarihler[::ufuk]
    ic, gruplar = [], {}
    for t in secili:
        g = p.loc[[t]]
        if len(g) < min_kesit:
            continue
        rf = g["fwd"].rank()
        satir = {"tarih": t}
        for b in BILESENLER:
            x = g[b]
            satir[b] = np.nan if x.nunique() < 2 else x.rank().corr(rf)
        ic.append(satir)
        gruplar[t] = g
    return pd.DataFrame(ic).set_index("tarih") if ic else pd.DataFrame(), gruplar


def ic_den_agirlik(ic_ort, onceki, buzulme=0.5):
    """Pozitif IC'li bileşenlere ağırlık; önceki ağırlıklara doğru küçültme (aşırı uyumu frenler)."""
    pos = {b: max(float(ic_ort.get(b, 0) or 0), 0.0) for b in BILESENLER}
    t = sum(pos.values())
    if t <= 0:
        return dict(onceki)
    yeni = {b: pos[b] / t for b in BILESENLER}
    to = sum(onceki.values()) or 1
    return {b: round(buzulme * onceki[b] / to + (1 - buzulme) * yeni[b], 4) for b in BILESENLER}


def ust_dilim_fazla(g, w, oran=0.2):
    sk = skor(g, w)
    esik = sk.quantile(1 - oran)
    return g.loc[sk >= esik, "fwd"].mean() - g["fwd"].mean()


def ogren(bil, maske, endeks_close, mevcut_w, min_donem=24, min_egitim=12, t_esik=1.5):
    """Walk-forward: uyarlanan ağırlıklar sabit (mevcut) ağırlıkları geçiyor mu?"""
    p = panel(bil, maske, endeks_close)
    if p.empty:
        return {"durum": "veri yok"}
    ic, gruplar = donem_ozeti(p)
    if len(ic) < min_egitim + 4:
        return {"durum": f"yetersiz dönem ({len(ic)})", "ic": ic}
    tarihler = list(ic.index)
    sabit, uyar = [], []
    for i in range(min_egitim, len(tarihler)):
        # i. dönemin ileri getirisi i+1'de gerçekleşir; ağırlık i-1'e kadarki IC'lerden
        gecmis = ic.iloc[: i - 1] if i - 1 > 0 else ic.iloc[:0]
        if len(gecmis) < min_egitim - 1:
            continue
        w_t = ic_den_agirlik(gecmis.mean().to_dict(), VARSAYILAN_W)
        g = gruplar[tarihler[i]]
        sabit.append(ust_dilim_fazla(g, mevcut_w))
        uyar.append(ust_dilim_fazla(g, w_t))
    sabit, uyar = np.array(sabit), np.array(uyar)
    fark = uyar - sabit
    n = len(fark)
    t_stat = float(fark.mean() / (fark.std(ddof=1) / np.sqrt(n))) if n > 2 and fark.std() > 0 else 0.0
    t_sabit = float(sabit.mean() / (sabit.std(ddof=1) / np.sqrt(n))) if n > 2 and sabit.std() > 0 else 0.0
    oneri = ic_den_agirlik(ic.mean().to_dict(), VARSAYILAN_W)
    kabul = bool(n >= min_donem and fark.mean() > 0 and t_stat >= t_esik)
    return {
        "durum": "ok", "donem": n, "kabul": kabul,
        "ic_ort": ic.mean().round(4).to_dict(),
        "sabit_fazla_%": round(float(sabit.mean() * 100), 2) if n else np.nan,
        "sabit_t": round(t_sabit, 2),
        "uyarlanan_fazla_%": round(float(uyar.mean() * 100), 2) if n else np.nan,
        "fark_t": round(t_stat, 2),
        "oneri": oneri,
    }


# =============================================================== karne (canlı takip)
def karne(tahmin_df, fiyat, endeks_close, ufuk=UFUK):
    """Geçmiş günlük listelerin 'ufuk' gün sonraki gerçekleşen getirisi (XU100'e karşı)."""
    if tahmin_df is None or tahmin_df.empty:
        return None, pd.DataFrame()
    sonuc = []
    e = endeks_close
    for _, r in tahmin_df.iterrows():
        s, t0 = r["hisse"], pd.Timestamp(r["tarih"])
        if s not in fiyat:
            continue
        c = fiyat[s]
        konum = c.index.searchsorted(t0, side="right") - 1
        if konum < 0 or konum + ufuk >= len(c):
            continue
        g = c.iloc[konum + ufuk] / c.iloc[konum] - 1
        ek = e.index.searchsorted(c.index[konum], side="right") - 1
        if ek < 0 or ek + ufuk >= len(e):
            continue
        eg = e.iloc[ek + ufuk] / e.iloc[ek] - 1
        sonuc.append({"tarih": t0.date(), "hisse": s, "skor": r["skor"],
                      "getiri": g, "endeks": eg, "fazla": g - eg})
    d = pd.DataFrame(sonuc)
    if d.empty:
        return None, d
    ozet = {"kapanan": len(d), "ort_getiri_%": round(d["getiri"].mean() * 100, 2),
            "ort_fazla_%": round(d["fazla"].mean() * 100, 2),
            "endeksi_yenme_%": round((d["fazla"] > 0).mean() * 100, 1)}
    return ozet, d


# =============================================================== BlackRock TUR sepeti
def tur_sepet_ayristir(metin):
    """iShares holdings CSV → (pay_sayisi, tarih, DataFrame[hisse, agirlik])."""
    satirlar = metin.splitlines()
    pay, tarih = np.nan, None
    bas = None
    import csv  # noqa: PLC0415
    for i, ham in enumerate(satirlar[:30]):
        try:
            alan = next(csv.reader([ham.lstrip("\ufeff")]))
        except Exception:  # noqa: BLE001
            continue
        if not alan:
            continue
        ad = alan[0].strip()
        if ad.startswith("Shares Outstanding") and len(alan) > 1:
            try:
                pay = float(alan[-1].replace(",", ""))
            except ValueError:
                pass
        elif ad.startswith("Fund Holdings as of") and len(alan) > 1:
            try:
                tarih = pd.to_datetime(alan[-1]).date()
            except Exception:  # noqa: BLE001
                tarih = None
        elif ad == "Ticker":
            bas = i
            break
    if bas is None:
        raise ValueError("TUR CSV başlığı bulunamadı")
    gov = []
    for l in satirlar[bas:]:
        if not l.strip() or l.startswith("\xa0") or l.startswith('"The content'):
            break
        gov.append(l)
    df = pd.read_csv(io.StringIO("\n".join(gov)))
    df = df[df.get("Asset Class", "Equity").astype(str).str.contains("Equity", na=False)]
    w = pd.to_numeric(df["Weight (%)"].astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({"hisse": df["Ticker"].astype(str).str.strip().str.upper(),
                        "agirlik": w}).dropna()
    return pay, tarih, out.sort_values("agirlik", ascending=False)


def tur_sepet_indir():
    """Birden fazla adres dener; CSV başlığı içeren ilk yanıtı döndürür."""
    import urllib.request  # noqa: PLC0415
    son_hata = None
    for url in TUR_URLLER:
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                               "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
                "Accept": "text/csv,application/octet-stream,*/*",
                "Referer": "https://www.ishares.com/us/products/239606/ishares-msci-turkey-etf"})
            with urllib.request.urlopen(req, timeout=30) as y:
                metin = y.read().decode("utf-8-sig", errors="replace")
            if "Ticker" in metin[:5000]:
                return metin
            son_hata = f"{url[:60]}… CSV değil, ilk 200 karakter: {metin[:200]!r}"
        except Exception as ex:  # noqa: BLE001
            son_hata = f"{url[:60]}… {ex}"
    raise RuntimeError(son_hata)


def tur_kaydet(bugun, tur_kapanis):
    """Sepeti indir, pay sayısı + ağırlıkları geçmişe ekle. Hata olursa sessizce atla."""
    try:
        pay, tarih, sepet = tur_sepet_ayristir(tur_sepet_indir())
    except Exception as ex:  # noqa: BLE001
        print(f"  TUR sepeti alınamadı: {ex}")
        return None
    tarih = str(tarih or bugun)
    p = _csv_oku(TUR_PAY, ["tarih", "pay", "fiyat"])
    p = p[p["tarih"] != tarih]
    p = pd.concat([p, pd.DataFrame([{"tarih": tarih, "pay": pay, "fiyat": tur_kapanis}])])
    p.sort_values("tarih").to_csv(TUR_PAY, index=False)
    a = _csv_oku(TUR_AGIRLIK, ["tarih", "hisse", "agirlik"])
    a = a[a["tarih"] != tarih]
    sepet = sepet.assign(tarih=tarih)[["tarih", "hisse", "agirlik"]]
    pd.concat([a, sepet]).to_csv(TUR_AGIRLIK, index=False)
    return sepet


def tur_ozet():
    """ETF akışı (pay değişimi × fiyat, $) ve ağırlığı en çok değişen hisseler."""
    p = _csv_oku(TUR_PAY, ["tarih", "pay", "fiyat"]).dropna().sort_values("tarih")
    ak = None
    if len(p) >= 2:
        p["akis_usd"] = p["pay"].diff() * p["fiyat"]
        ak = {"son_gun_mUSD": round(p["akis_usd"].iloc[-1] / 1e6, 2),
              "son_5_kayit_mUSD": round(p["akis_usd"].tail(5).sum() / 1e6, 2),
              "son_20_kayit_mUSD": round(p["akis_usd"].tail(20).sum() / 1e6, 2),
              "kayit": len(p)}
    a = _csv_oku(TUR_AGIRLIK, ["tarih", "hisse", "agirlik"])
    deg = None
    if a["tarih"].nunique() >= 2:
        t = sorted(a["tarih"].unique())
        son, ilk = t[-1], t[max(0, len(t) - 21)]
        x = a[a["tarih"] == son].set_index("hisse")["agirlik"]
        y = a[a["tarih"] == ilk].set_index("hisse")["agirlik"]
        deg = (x.subtract(y, fill_value=0)).sort_values()
    return ak, deg


# =============================================================== yardımcılar
def _csv_oku(yol, kolonlar):
    try:
        d = pd.read_csv(yol, dtype={"tarih": str})
        return d
    except Exception:
        return pd.DataFrame(columns=kolonlar)


def _tr_bugun():
    return (datetime.now(timezone.utc) + timedelta(hours=3)).date()


def piyasa_verisi():
    """XU100, USDTRY, EEM, TUR — tvDatafeed."""
    from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
    tv = TvDatafeed()
    out = {}
    for ad, (sym, bor) in {"xu100": ("XU100", "BIST"), "usdtry": ("USDTRY", "FX_IDC"),
                           "eem": ("EEM", "AMEX"), "tur": ("TUR", "NASDAQ")}.items():
        d = None
        for _ in range(3):
            try:
                d = tv.get_hist(sym, exchange=bor, interval=Interval.in_daily, n_bars=900)
                if d is not None and len(d):
                    break
            except Exception:  # noqa: BLE001
                d = None
        if d is None or not len(d):
            raise RuntimeError(f"{sym} indirilemedi")
        d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        d.index = pd.to_datetime(d.index).normalize()
        out[ad] = d[~d.index.duplicated(keep="last")]
    return out


def yarim_bar_at(veri):
    """Seans içindeyse bugünün yarım mumunu at (TR 18:15 öncesi)."""
    simdi = datetime.now(timezone.utc) + timedelta(hours=3)
    if simdi.weekday() < 5 and (simdi.hour, simdi.minute) < (18, 15):
        bugun = pd.Timestamp(simdi.date())
        for s in list(veri):
            veri[s] = veri[s][veri[s].index.normalize() < bugun]
    return veri


# =============================================================== çalıştırma
def calistir(haftalik=False, rapor_yolu="balina.md", ogrenme=True):
    import bist_veri  # noqa: PLC0415
    os.makedirs(KLASOR, exist_ok=True)
    bugun = _tr_bugun()
    print("Piyasa verisi…")
    pv = piyasa_verisi()
    pv["xu100"] = yarim_bar_at({"x": pv["xu100"]})["x"]
    r = rejim_tablosu(pv["xu100"], pv["usdtry"], pv["eem"], pv["tur"])
    son = r.dropna(subset=["xu100_usd"]).iloc[-1]

    # rejim geçmişi + değişim alarmı
    rg = _csv_oku(REJIM_GECMIS, ["tarih", "rejim", "skor"])
    onceki = rg["rejim"].iloc[-1] if len(rg) else None
    rg = rg[rg["tarih"] != str(bugun)]
    rg = pd.concat([rg, pd.DataFrame([{"tarih": str(bugun), "rejim": son["rejim"],
                                       "skor": int(son["skor"])}])])
    rg.to_csv(REJIM_GECMIS, index=False)
    degisti = onceki is not None and onceki != son["rejim"]

    print("BlackRock TUR sepeti…")
    sepet = tur_kaydet(bugun, float(pv["tur"]["close"].iloc[-1]))

    print("Hisseler…")
    likit_filtre = not haftalik  # haftalık öğrenme hayatta-kalan yanlılığından kaçınır
    bist_veri.CFG.n_bars = 900 if haftalik else 400
    veri = bist_veri.veri_getir(likit_filtre=likit_filtre)
    for sym in list(veri):  # tvDatafeed saatli index döndürür → endeksle aynı güne hizala
        d = veri[sym].copy()
        d.index = pd.to_datetime(d.index).normalize()
        veri[sym] = d[~d.index.duplicated(keep="last")]
    veri = yarim_bar_at(veri)
    endeks = pv["xu100"]["close"]
    bil = {s: bilesenler(d, endeks) for s, d in veri.items()}
    w = agirlik_oku()

    # bugünün listesi (yalnız bugün likit olanlar)
    sepet_set = set(sepet["hisse"]) if sepet is not None else set(
        _csv_oku(TUR_AGIRLIK, ["tarih", "hisse", "agirlik"]).pipe(
            lambda a: a[a["tarih"] == a["tarih"].max()]["hisse"] if len(a) else []))
    satir = []
    for s, k in bil.items():
        x = k.iloc[-1]
        if x[BILESENLER].isna().any() or x["_tl_hacim"] < bist_veri.CFG.min_likit_mtl * 1e6:
            continue
        sk = float(skor(k.iloc[[-1]], w).iloc[0])
        satir.append({"hisse": s, "skor": round(sk, 1), "kapanis": round(x["_close"], 2),
                      "stop_2atr": round(x["_close"] - 2 * x["_atr"], 2),
                      "cmf": round(x["cmf"] * 0.25, 3), "balina_gun": int(round(x["balina"] * 3)),
                      "dagitim_gun": int(round(-x["dagitim"] * 3)), "sessiz": int(x["sessiz"]),
                      "blackrock": "✓" if s in sepet_set else "",
                      "tl_hacim_m": round(x["_tl_hacim"] / 1e6, 0)})
    liste = pd.DataFrame(satir).sort_values("skor", ascending=False) if satir else pd.DataFrame()
    ust = liste[liste["skor"] >= MIN_SKOR].head(TOP_N) if len(liste) else liste

    # tahmin kaydı (karne için)
    th = _csv_oku(TAHMIN, ["tarih", "hisse", "skor", "kapanis", "rejim"])
    th = th[th["tarih"] != str(bugun)]
    if len(ust):
        yeni = ust[["hisse", "skor", "kapanis"]].assign(tarih=str(bugun), rejim=son["rejim"])
        th = pd.concat([th, yeni[["tarih", "hisse", "skor", "kapanis", "rejim"]]])
    th.to_csv(TAHMIN, index=False)

    bolumler = {"rejim": r, "son": son, "degisti": degisti, "onceki": onceki,
                "liste": ust, "sepet": sepet, "w": w}
    if haftalik:
        fiyat = {s: d["close"] for s, d in veri.items()}
        bolumler["karne"] = karne(th, fiyat, endeks)
        bolumler["rejim_dogru"] = rejim_dogrula(r)
        if ogrenme:
            print("Öğrenme (walk-forward)…")
            maske = bist_veri.likidite_maskesi(veri)
            o = ogren(bil, maske, endeks, w)
            bolumler["ogren"] = o
            _ogrenme_kaydet(bugun, o, w)
    md = rapor_md(bugun, bolumler, haftalik)
    with open(rapor_yolu, "w", encoding="utf-8") as f:
        f.write(md)
    # iş akışı için çıktılar
    _gh_cikti("rejim", son["rejim"])
    _gh_cikti("rejim_degisti", "true" if degisti else "false")
    _gh_cikti("oneri", "true" if os.path.exists(ONERI) else "false")
    print(md)
    return bolumler


def _ogrenme_kaydet(bugun, o, w):
    if o.get("durum") != "ok":
        if os.path.exists(ONERI):
            os.remove(ONERI)
        return
    g = _csv_oku(OGRENME, [])
    satir = {"tarih": str(bugun), "donem": o["donem"], "sabit_fazla_%": o["sabit_fazla_%"],
             "sabit_t": o["sabit_t"], "uyarlanan_fazla_%": o["uyarlanan_fazla_%"],
             "fark_t": o["fark_t"], "kabul": o["kabul"],
             **{f"ic_{b}": o["ic_ort"].get(b) for b in BILESENLER}}
    g = g[g.get("tarih", pd.Series(dtype=str)) != str(bugun)] if len(g) else g
    pd.concat([g, pd.DataFrame([satir])]).to_csv(OGRENME, index=False)
    if o["kabul"]:
        with open(ONERI, "w", encoding="utf-8") as f:
            json.dump({"tarih": str(bugun), "agirliklar": o["oneri"], "onceki": w,
                       "kanit": {k: o[k] for k in ("donem", "sabit_fazla_%", "uyarlanan_fazla_%",
                                                   "fark_t")}},
                      f, ensure_ascii=False, indent=2)
    elif os.path.exists(ONERI):
        os.remove(ONERI)


def _gh_cikti(ad, deger):
    yol = os.environ.get("GITHUB_OUTPUT")
    if yol:
        with open(yol, "a", encoding="utf-8") as f:
            f.write(f"{ad}={deger}\n")


# =============================================================== rapor
def _f(x, d=2):
    try:
        return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:
        return str(x)


ACIKLAMA = {"RİSK-ON": "🟢 Yabancı para giriyor — alımlar için uygun ortam.",
            "NÖTR": "🟡 Kararsız — pozisyonları küçük tut, seçici ol.",
            "RİSK-OFF": "🔴 Yabancı çıkıyor — yeni alımda çok temkinli ol, nakit ağırlığını artır."}


def rapor_md(bugun, b, haftalik):
    s = b["son"]
    L = [f"# 🐋 Balina Motoru — {bugun}", ""]
    if b["degisti"]:
        L += [f"> ⚠️ **REJİM DEĞİŞTİ:** {b['onceki']} → **{s['rejim']}**", ""]
    L += [f"## Rejim: **{s['rejim']}** (skor {int(s['skor'])}/4)", ACIKLAMA[s["rejim"]], "",
          "| Bileşen | Değer | Puan |", "|---|---|---|",
          f"| XU100 dolar bazlı trend | {_f(s['xu100_usd'], 4)} $ | {int(s['s_trend']):+d} |",
          f"| Gelişen piyasalara göre güç (20g) | %{_f(s['goreli_20g'] * 100, 1)} | {int(s['s_goreli']):+d} |",
          f"| BlackRock TUR ETF para akışı (CMF20) | {_f(s['tur_cmf'], 3)} | {int(s['s_tur_akis']):+d} |",
          f"| Kur stresi (USDTRY vol z) | {_f(s['kur_stres_z'], 2)} | {int(s['s_kur']):+d} |", ""]

    L += [f"## Balina birikimi — skor ≥ {int(MIN_SKOR)} (en fazla {TOP_N})"]
    if s["rejim"] == "RİSK-OFF":
        L.append("_Rejim RİSK-OFF: liste yalnızca izleme amaçlıdır._")
    lst = b["liste"]
    if lst is None or not len(lst):
        L.append("Bugün eşiği geçen hisse yok.")
    else:
        L += ["| Hisse | Skor | Kapanış | Stop (2·ATR) | CMF | Balina g. | Dağıtım g. | Sessiz | BlackRock | Hacim mTL |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, x in lst.iterrows():
            L.append(f"| **{x['hisse']}** | {_f(x['skor'], 0)} | {_f(x['kapanis'])} | {_f(x['stop_2atr'])} | "
                     f"{_f(x['cmf'], 3)} | {x['balina_gun']} | {x['dagitim_gun']} | {'✓' if x['sessiz'] else ''} | "
                     f"{x['blackrock']} | {_f(x['tl_hacim_m'], 0)} |")
    L.append("")

    ak, deg = tur_ozet()
    L.append("## BlackRock TUR ETF (iShares MSCI Turkey)")
    if ak:
        L.append(f"ETF'e para akışı: son kayıt **{_f(ak['son_gun_mUSD'])} m$**, son 5 kayıt "
                 f"**{_f(ak['son_5_kayit_mUSD'])} m$**, son 20 kayıt **{_f(ak['son_20_kayit_mUSD'])} m$** "
                 f"({ak['kayit']} günlük kayıt).")
    else:
        L.append("Akış için en az 2 günlük kayıt gerekiyor (her gün otomatik birikiyor).")
    if deg is not None and len(deg):
        art = deg[deg > 0].tail(5)[::-1]
        az = deg[deg < 0].head(5)
        if len(art):
            L.append("Ağırlığı artan: " + ", ".join(f"{h} +{_f(v)}p" for h, v in art.items()))
        if len(az):
            L.append("Ağırlığı azalan: " + ", ".join(f"{h} {_f(v)}p" for h, v in az.items()))
    elif b["sepet"] is not None:
        L.append("En büyük 10: " + ", ".join(f"{h} %{_f(v, 1)}" for h, v in
                                             b["sepet"].head(10).set_index("hisse")["agirlik"].items()))
    L.append("")

    if haftalik:
        L.append("## Karne — geçmiş listelerin gerçekleşen sonucu (20 işlem günü, XU100'e karşı)")
        oz, _ = b.get("karne", (None, None))
        if oz:
            L.append(f"Kapanan {oz['kapanan']} tahmin · ortalama getiri %{_f(oz['ort_getiri_%'])} · "
                     f"endekse göre fazla **%{_f(oz['ort_fazla_%'])}** · endeksi yenme oranı "
                     f"**%{_f(oz['endeksi_yenme_%'], 1)}**")
        else:
            L.append("Henüz 20 günü dolan tahmin yok — karne biriktikçe dolacak.")
        rd = b.get("rejim_dogru")
        if rd is not None and len(rd):
            L += ["", "**Rejim geçmişte işe yaradı mı?** (XU100 $, sonraki 20 gün, örtüşmesiz)",
                  "| Rejim | Örnek | Ort. getiri | Pozitif oran |", "|---|---|---|---|"]
            for rj, x in rd.iterrows():
                L.append(f"| {rj} | {int(x['ornek'])} | %{_f(x['ort_getiri'] * 100, 1)} | %{_f(x['pozitif_oran'] * 100, 0)} |")
        o = b.get("ogren")
        if o:
            L += ["", "## Öğrenme (walk-forward)"]
            if o.get("durum") != "ok":
                L.append(f"Öğrenme yapılamadı: {o.get('durum')}")
            else:
                L.append(f"{o['donem']} örtüşmesiz dönem. Üst %20 skorlu hisselerin endekse göre fazla "
                         f"getirisi: mevcut ağırlıklar **%{_f(o['sabit_fazla_%'])}** (t={_f(o['sabit_t'])}), "
                         f"uyarlanan **%{_f(o['uyarlanan_fazla_%'])}** (fark t={_f(o['fark_t'])}).")
                L.append("Bileşen IC'leri: " + ", ".join(f"{k} {_f(v, 3)}" for k, v in o["ic_ort"].items()))
                if o["kabul"]:
                    L.append("✅ **Yeni ağırlıklar kanıt eşiğini geçti — onayın için Pull Request açıldı.** "
                             "Birleştirmezsen hiçbir şey değişmez.")
                else:
                    L.append("Yeni ağırlıklar eşiği geçmedi (t ≥ 1,5 ve ≥ 24 dönem) — mevcutlar korunuyor.")
                if o["sabit_t"] < 1.0:
                    L.append("⚠️ Mevcut skorun kendisi de henüz istatistiksel olarak güçlü değil; listeyi "
                             "tek başına alım sinyali olarak değil, filtre olarak kullan.")
        L.append("")
    L.append("Aktif ağırlıklar: " + ", ".join(f"{k} {_f(v, 2)}" for k, v in b["w"].items()))
    L += ["", "_Bilgi amaçlıdır, yatırım tavsiyesi değildir. Kararlar yatırımcıya aittir._"]
    return "\n".join(L)


# =============================================================== selftest
def _sentetik(n, rng, drift=0.0003, vol=0.02, base=100.0, idx=None):
    c = base * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    o = np.r_[base, c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.01, n)))
    v = rng.lognormal(13, 0.5, n)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=idx)


def selftest():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=900)
    xu, us, ee, tu = (_sentetik(900, rng, idx=idx), _sentetik(900, rng, 0.001, 0.006, 30, idx),
                      _sentetik(900, rng, 0.0002, 0.01, 40, idx), _sentetik(900, rng, 0, 0.02, 30, idx))
    r = rejim_tablosu(xu, us, ee, tu)
    assert set(r["rejim"].unique()) <= {"RİSK-ON", "NÖTR", "RİSK-OFF"}
    assert r["skor"].between(-4, 4).all()
    print(rejim_dogrula(r))

    # 1) Rastgele yürüyüşte öğrenme kabul ETMEMELİ (sahte kenar yok)
    veri = {f"R{i}": _sentetik(900, rng, idx=idx) for i in range(60)}
    bil = {s: bilesenler(d, xu["close"]) for s, d in veri.items()}
    o = ogren(bil, None, xu["close"], dict(VARSAYILAN_W))
    print("rastgele:", {k: o[k] for k in ("donem", "sabit_fazla_%", "uyarlanan_fazla_%", "fark_t", "kabul")})
    assert o["durum"] == "ok" and not o["kabul"], "rastgele veride kabul edilmemeli"

    # 2) İleriye bakma kontrolü: bileşenler gelecekteki barları değiştirince DEĞİŞMEMELİ
    d0 = veri["R0"].copy()
    k1 = bilesenler(d0, xu["close"])
    d0.iloc[-50:, :] = d0.iloc[-50:, :] * 3
    k2 = bilesenler(d0, xu["close"])
    pd.testing.assert_frame_equal(k1.iloc[:-50], k2.iloc[:-50])

    # 3) Gerçek kenar ekle: 'balina' bileşeni ileri getiriyi taşısın → öğrenme fark etmeli
    rng2 = np.random.default_rng(11)
    veri2 = {}
    for i in range(80):
        d = _sentetik(900, rng2, idx=idx)
        bil_i = bilesenler(d, xu["close"])
        sinyal = bil_i["cmf"].fillna(0).values
        # cmf yüksekse sonraki günler +; nedensel (geçmiş cmf → gelecek getiri)
        ek = np.r_[0, sinyal[:-1]] * 0.004
        c = d["close"].values * np.exp(np.cumsum(ek))
        oran = c / d["close"].values
        for kol in ("open", "high", "low", "close"):
            d[kol] = d[kol].values * oran
        veri2[f"E{i}"] = d
    bil2 = {s: bilesenler(d, xu["close"]) for s, d in veri2.items()}
    o2 = ogren(bil2, None, xu["close"], dict(VARSAYILAN_W))
    print("kenarlı:", {k: o2[k] for k in ("sabit_fazla_%", "sabit_t", "fark_t", "kabul")},
          "IC cmf:", o2["ic_ort"]["cmf"])
    assert o2["ic_ort"]["cmf"] > 0.05, "gerçek kenarı görmeli"
    assert o2["sabit_fazla_%"] > 0
    # cmf'yi yok sayan ağırlıklar canlıdaysa, uyarlanan şema farkı yakalayıp öneri yapmalı
    kotu_w = {b: (0.0 if b == "cmf" else 0.1) for b in BILESENLER}
    kotu_w["dagitim"], kotu_w["ma50"] = 0.4, 0.4
    o3 = ogren(bil2, None, xu["close"], kotu_w)
    print("kötü ağırlık:", {k: o3[k] for k in ("sabit_fazla_%", "uyarlanan_fazla_%", "fark_t", "kabul")})
    assert o3["kabul"], "kenarı kaçıran ağırlıklar düzeltilmeli"

    # 4) TUR CSV ayrıştırma
    ornek = ('iShares MSCI Turkey ETF\n"Fund Holdings as of","Dec 11, 2026"\n'
             '"Inception Date","Mar 26, 2008"\n"Shares Outstanding","5,700,000.00"\n'
             '"Stock","-"\n"Bond","-"\n"Cash","-"\n"Other","-"\n \n'
             'Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date\n'
             '"ASELS","ASELSAN ELEKTRONIK SANAYI VE TICARET","Industrials","Equity","48,365,000.12","11.22","48,365,000.12","1,000","1.00","Turkey","Istanbul Stock Exchange","TRY","1.00","TRY","-"\n'
             '"BIMAS","BIM BIRLESIK MAGAZALAR","Consumer Staples","Equity","31,000,000","7.23","31,000,000","1","1","Turkey","Istanbul Stock Exchange","TRY","1","TRY","-"\n'
             '"USD","USD CASH","Cash and/or Derivatives","Cash","10","0.01","10","10","1","United States","-","USD","1","USD","-"\n'
             ' \n"The content contained herein is owned or licensed by BlackRock"\n')
    pay, tarih, sp = tur_sepet_ayristir(ornek)
    assert pay == 5_700_000 and str(tarih) == "2026-12-11"
    assert list(sp["hisse"]) == ["ASELS", "BIMAS"] and abs(sp["agirlik"].iloc[0] - 11.22) < 1e-9

    # 5) rapor üretimi
    son = r.dropna(subset=["xu100_usd"]).iloc[-1]
    md = rapor_md(_tr_bugun(), {"rejim": r, "son": son, "degisti": True, "onceki": "NÖTR",
                                "liste": pd.DataFrame(), "sepet": sp, "w": VARSAYILAN_W,
                                "karne": (None, None), "rejim_dogru": rejim_dogrula(r), "ogren": o},
                   haftalik=True)
    assert "Rejim" in md and "Öğrenme" in md
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gunluk", action="store_true")
    ap.add_argument("--haftalik", action="store_true")
    ap.add_argument("--ogrenme-yok", action="store_true")
    ap.add_argument("--rapor", default="balina.md")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gunluk or a.haftalik:
        calistir(haftalik=a.haftalik, rapor_yolu=a.rapor, ogrenme=not a.ogrenme_yok)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
