"""
MİNİ-ALADDİN — BlackRock'ın izini süren, onun gibi düşünen, portföyünün riskini ölçen motor
=========================================================================================

Aladdin bir "al-sat sinyali" makinesi değildir: kimin elinde ne var, risk nereden geliyor,
kriz gelirse ne olur — bunu tek ekranda gösterir. Bu motor aynı mantığı bireysel ölçekte kurar.

  1) İZ        BlackRock ne yapıyor?  TUR ETF (iShares MSCI Turkey) sepeti + para akışı,
               EEM'e göre Türkiye ilgisi, MSCI endeks gözden geçirme takvimi (pasif fon akışları).
  2) DÜŞÜNCE   Aladdin süreci: makro rejim → faktörler (değer, kalite, momentum, düşük oynaklık,
               kurumsal büyüklük) → rejime göre faktör ağırlığı → risk bütçeli MODEL PORTFÖY.
  3) RİSK      Senin portföyün: risk katkısı (ağırlık ≠ risk), 1 aylık VaR/CVaR, beta,
               etkin bahis sayısı, korelasyon kümeleri, likidite (kaç günde çıkılır), en kötü düşüş.
  4) SENARYO   Kriz provası: BIST −%17 (Eylül 2026 tekrarı), kur şoku, petrol şoku, banka şoku,
               geçmişin en kötü 20 günü portföyüne aynen uygulanır.
  5) EKSTRA    Aylık katkının (50.000 TL) risk bütçesine ve rejime göre dağıtımı, uyarılar,
               model portföy karnesi (her hafta kaydedilir, sonra endekse karşı ölçülür),
               faktör kanıtı (walk-forward IC — hangi faktör BIST'te gerçekten çalışıyor).

Çıktılar: aladdin.md (mail), data/aladdin/panel.json (canlı panel), data/aladdin/*.csv (geçmiş)

Kullanım:
  python mini_aladdin.py --selftest
  python mini_aladdin.py --gunluk  --rapor aladdin.md
  python mini_aladdin.py --haftalik --rapor aladdin.md
  python mini_aladdin.py --haftalik --portfoy "THYAO:100,ASELS:50"   # elle portföy
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import warnings
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

KLASOR = os.path.join("data", "aladdin")
PANEL = os.path.join(KLASOR, "panel.json")
MODEL_GECMIS = os.path.join(KLASOR, "model_gecmisi.csv")
TUR_GECMIS = os.path.join(KLASOR, "tur_sepet.csv")
PLAN = os.path.join("data", "yatirim_plani.json")

MIN_LIKIT_MTL = 100.0       # model portföy evreni: 20g ort. ≥ 100M TL
MODEL_N = 12
MAKS_HISSE = 0.15
MAKS_SEKTOR = 0.35
GUN_YIL = 252

FAKTORLER = ["deger", "kalite", "momentum", "dusuk_oynaklik", "buyukluk"]
FAKTOR_AD = {"deger": "Değer", "kalite": "Kalite", "momentum": "Momentum",
             "dusuk_oynaklik": "Düşük oynaklık", "buyukluk": "Kurumsal büyüklük"}
# BlackRock'ın faktör rotasyonu mantığı: risk iştahı yüksekken momentum/değer,
# düşükken kalite/düşük oynaklık
REJIM_FAKTOR_W = {
    "RİSK-ON":  {"deger": .25, "kalite": .20, "momentum": .35, "dusuk_oynaklik": .10, "buyukluk": .10},
    "NÖTR":     {"deger": .25, "kalite": .25, "momentum": .20, "dusuk_oynaklik": .15, "buyukluk": .15},
    "RİSK-OFF": {"deger": .15, "kalite": .30, "momentum": .10, "dusuk_oynaklik": .30, "buyukluk": .15},
}
# rejime göre bu ay piyasaya girilecek katkı oranı (kalanı hesapta nakit bekler)
REJIM_YATIRIM = {"RİSK-ON": 1.0, "NÖTR": 0.75, "RİSK-OFF": 0.4}

MAKRO = {"xu100": ("XU100", "BIST"), "xbank": ("XBANK", "BIST"), "usdtry": ("USDTRY", "FX_IDC"),
         "eem": ("EEM", "AMEX"), "tur": ("TUR", "NASDAQ"), "brent": ("UKOIL", "TVC")}

SENARYOLAR = [  # (ad, sürücü, şok)
    ("Eylül 2026 tekrarı: BIST −%17", "xu100", -0.17),
    ("Sert düzeltme: BIST −%25", "xu100", -0.25),
    ("Kur şoku: USDTRY +%15", "usdtry", 0.15),
    ("Orta Doğu / petrol +%30", "brent", 0.30),
    ("Banka krizi: XBANK −%25", "xbank", -0.25),
]

# MSCI çeyreklik endeks gözden geçirmeleri: duyuru ~Şubat/Mayıs/Ağustos/Kasım ikinci haftası,
# yürürlük ayın son iş günü kapanışı. Pasif fonlar (iShares dahil) yürürlük günü alır/satar.
MSCI_AYLAR = (2, 5, 8, 11)


# ============================================================ yardımcılar
def _tr_bugun():
    return (datetime.now(timezone.utc) + timedelta(hours=3)).date()


def _f(x, d=1):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "–"
        return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:  # noqa: BLE001
        return str(x)


def _z(s):
    s = pd.to_numeric(s, errors="coerce")
    lo, hi = s.quantile(0.02), s.quantile(0.98)
    s = s.clip(lo, hi)
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0


def _norm_idx(d):
    d = d.copy()
    d.index = pd.to_datetime(d.index).normalize()
    return d[~d.index.duplicated(keep="last")]


def _csv_oku(yol):
    try:
        return pd.read_csv(yol, dtype={"tarih": str})
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


# ============================================================ VERİ
def tv_indir(sym, borsa, n=800):
    from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
    if not hasattr(tv_indir, "tv"):
        tv_indir.tv = TvDatafeed()
    for _ in range(3):
        try:
            d = tv_indir.tv.get_hist(sym, exchange=borsa, interval=Interval.in_daily, n_bars=n)
            if d is not None and len(d):
                return _norm_idx(d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]])
        except Exception:  # noqa: BLE001
            pass
    return None


def makro_indir():
    out = {}
    for ad, (s, b) in MAKRO.items():
        d = tv_indir(s, b)
        if d is not None:
            out[ad] = d
        else:
            print(f"  makro {s} alınamadı")
    if "xu100" not in out:
        raise RuntimeError("XU100 indirilemedi")
    return out


TEMEL_KOLON = ["name", "close", "volume", "average_volume_10d_calc", "market_cap_basic", "sector",
               "price_earnings_ttm", "price_book_fq", "return_on_equity"]


def evren_tablosu():
    import bist_veri  # noqa: PLC0415
    for kolon in (TEMEL_KOLON, TEMEL_KOLON[:6], TEMEL_KOLON[:4]):
        try:
            df = bist_veri.bist_evren_tablosu(kolon, 2000)
            if df is not None and len(df):
                df = df.dropna(subset=["name"]).copy()
                df["name"] = df["name"].astype(str).str.upper()
                df = df[~df["name"].isin(bist_veri.HISSE_DISI)]
                for k in TEMEL_KOLON:
                    if k not in df:
                        df[k] = np.nan
                return df.drop_duplicates("name").set_index("name")
        except Exception as ex:  # noqa: BLE001
            print(f"  evren tablosu ({len(kolon)} kolon) hata: {ex}")
    raise RuntimeError("BIST evren tablosu alınamadı")


def hisse_indir(semboller, n=800):
    veri = {}
    for k, s in enumerate(semboller, 1):
        if k % 50 == 0:
            print(f"  {k}/{len(semboller)}")
        d = tv_indir(s, "BIST", n)
        if d is not None and len(d) >= 120:
            veri[s] = d
    return veri


def yarim_bar_at(veri):
    simdi = datetime.now(timezone.utc) + timedelta(hours=3)
    if simdi.weekday() < 5 and (simdi.hour, simdi.minute) < (18, 15):
        bugun = pd.Timestamp(simdi.date())
        return {s: d[d.index < bugun] for s, d in veri.items()}
    return veri


# ============================================================ 1) İZ — BlackRock
def tur_sepet_cek():
    """TUR sepeti: iShares JSON → stockanalysis.com yedek. (kaynak, DataFrame[hisse, agirlik])"""
    import urllib.request  # noqa: PLC0415
    ua = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}

    def al(url):
        with urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=30) as y:
            return y.read().decode("utf-8-sig", errors="replace")

    hatalar = []
    try:
        j = json.loads(al("https://www.ishares.com/us/products/239606/ishares-msci-turkey-etf/"
                          "1467271812596.ajax?tab=all&fileType=json"))
        sat = []
        for r in j.get("aaData", []):
            w = r[5]["raw"] if isinstance(r[5], dict) else r[5]
            if str(r[3]).lower().startswith("equity"):
                sat.append({"hisse": str(r[0]).strip().upper(), "agirlik": float(w)})
        if sat:
            return "iShares", pd.DataFrame(sat).sort_values("agirlik", ascending=False)
    except Exception as ex:  # noqa: BLE001
        hatalar.append(f"iShares: {ex}")
    try:
        tablolar = pd.read_html(io.StringIO(al("https://stockanalysis.com/etf/tur/holdings/")))
        t = next(x for x in tablolar if any("Weight" in str(c) for c in x.columns))
        sym = next(c for c in t.columns if "Symbol" in str(c))
        wk = next(c for c in t.columns if "Weight" in str(c))
        d = pd.DataFrame({"hisse": t[sym].astype(str).str.split(".").str[0].str.split(":").str[-1]
                          .str.strip().str.upper(),
                          "agirlik": pd.to_numeric(t[wk].astype(str).str.replace("%", "")
                                                   .str.replace(",", ""), errors="coerce")}).dropna()
        d = d[d["hisse"].str.match(r"^[A-Z0-9]{3,6}$")]
        if len(d):
            return "stockanalysis", d.sort_values("agirlik", ascending=False)
    except Exception as ex:  # noqa: BLE001
        hatalar.append(f"stockanalysis: {ex}")
    print("  TUR sepeti alınamadı: " + " | ".join(hatalar))
    return None, None


def tur_sepet_kaydet(bugun, sepet):
    g = _csv_oku(TUR_GECMIS)
    if sepet is not None and len(sepet):
        if len(g):
            g = g[g["tarih"] != str(bugun)]
        g = pd.concat([g, sepet.assign(tarih=str(bugun))[["tarih", "hisse", "agirlik"]]])
        g.to_csv(TUR_GECMIS, index=False)
    return g


def sepet_degisim(g, gun=20):
    if g is None or not len(g) or g["tarih"].nunique() < 2:
        return None
    t = sorted(g["tarih"].unique())
    son, ilk = t[-1], t[max(0, len(t) - 1 - gun)]
    x = g[g["tarih"] == son].set_index("hisse")["agirlik"]
    y = g[g["tarih"] == ilk].set_index("hisse")["agirlik"]
    return x.subtract(y, fill_value=0).sort_values()


def msci_takvim(bugun):
    """Sonraki MSCI çeyreklik gözden geçirme: yaklaşık duyuru ve yürürlük günü."""
    for yil in (bugun.year, bugun.year + 1):
        for ay in MSCI_AYLAR:
            son_gun = (pd.Timestamp(yil, ay, 1) + pd.offsets.BMonthEnd(0)).date()
            duyuru = (pd.Timestamp(yil, ay, 1) + pd.offsets.WeekOfMonth(week=1, weekday=1)).date()
            if son_gun >= bugun:
                return {"duyuru_yaklasik": str(duyuru), "yururluk": str(son_gun),
                        "gun_kaldi": (son_gun - bugun).days}
    return None


def iz_analizi(makro, sepet, sepet_gecmis, veri):
    from balina_motoru import cmf  # noqa: PLC0415
    tur, eem, usd = makro.get("tur"), makro.get("eem"), makro.get("usdtry")
    out = {}
    if tur is not None:
        c = tur["close"]
        dv = (c * tur["volume"])
        out["tur_cmf20"] = float(cmf(tur, 20).iloc[-1])
        out["tur_20g_%"] = float((c.iloc[-1] / c.iloc[-21] - 1) * 100) if len(c) > 21 else np.nan
        z = (dv.rolling(5).mean().iloc[-1] - dv.rolling(120).mean().iloc[-1]) / dv.rolling(120).std().iloc[-1]
        out["tur_hacim_z"] = float(z)
        if eem is not None:
            e = eem["close"].reindex(c.index).ffill()
            out["tur_eem_20g_%"] = float(((c / e).iloc[-1] / (c / e).iloc[-21] - 1) * 100)
    if usd is not None:
        u = usd["close"]
        out["usdtry_20g_%"] = float((u.iloc[-1] / u.iloc[-21] - 1) * 100)
    # BlackRock sepetindeki hisselerin son 20 gün davranışı
    if sepet is not None and len(sepet):
        sat = []
        for _, r in sepet.head(25).iterrows():
            d = veri.get(r["hisse"])
            if d is None or len(d) < 25:
                continue
            sat.append({"hisse": r["hisse"], "agirlik": round(r["agirlik"], 2),
                        "getiri_20g_%": round((d["close"].iloc[-1] / d["close"].iloc[-21] - 1) * 100, 1),
                        "cmf20": round(float(cmf(d, 20).iloc[-1]), 3)})
        out["sepet"] = sat
    deg = sepet_degisim(sepet_gecmis)
    if deg is not None:
        out["artan"] = {k: round(v, 2) for k, v in deg[deg > 0].tail(5)[::-1].items()}
        out["azalan"] = {k: round(v, 2) for k, v in deg[deg < 0].head(5).items()}
    return out


# ============================================================ 2) DÜŞÜNCE — faktörler + model portföy
def fiyat_faktorleri(d):
    c = d["close"]
    r = np.log(c).diff()
    return {
        "momentum": c.iloc[-22] / c.iloc[-min(len(c), 253)] - 1 if len(c) > 60 else np.nan,
        "oynaklik": r.tail(GUN_YIL).std() * np.sqrt(GUN_YIL),
        "tl_hacim20": float((c * d["volume"]).tail(20).mean()),
    }


def faktor_tablosu(evren, veri):
    sat = []
    for s, d in veri.items():
        ff = fiyat_faktorleri(d)
        e = evren.loc[s] if s in evren.index else pd.Series(dtype=float)
        sat.append({"hisse": s, "sektor": e.get("sector", np.nan),
                    "fk": e.get("price_earnings_ttm", np.nan), "pddd": e.get("price_book_fq", np.nan),
                    "roe": e.get("return_on_equity", np.nan), "pd": e.get("market_cap_basic", np.nan),
                    **ff})
    t = pd.DataFrame(sat).set_index("hisse")
    fk = pd.to_numeric(t["fk"], errors="coerce")
    pddd = pd.to_numeric(t["pddd"], errors="coerce")
    # değer: kazanç getirisi (1/FK, zarar edenler en düşük) + defter/piyasa
    ey = (1 / fk).where(fk > 0, -0.05)
    bp = (1 / pddd).where(pddd > 0, 0)
    t["deger"] = _z(_z(ey).fillna(0) + _z(bp).fillna(0))
    t["kalite"] = _z(pd.to_numeric(t["roe"], errors="coerce")).fillna(0)
    t["momentum"] = _z(t["momentum"]).fillna(0)
    t["dusuk_oynaklik"] = _z(-t["oynaklik"]).fillna(0)
    pdv = pd.to_numeric(t["pd"], errors="coerce")
    t["buyukluk"] = _z(np.log(pdv.where(pdv > 0))).fillna(_z(np.log(t["tl_hacim20"])))
    t["sektor"] = t["sektor"].fillna("Diğer")
    return t


def bilesik_skor(t, rejim):
    w = REJIM_FAKTOR_W.get(rejim, REJIM_FAKTOR_W["NÖTR"])
    return sum(w[f] * t[f] for f in FAKTORLER)


def _tavanla(w, sektor, maks_h=MAKS_HISSE, maks_s=MAKS_SEKTOR):
    """Hisse ve sektör tavanlarını su-doldurma ile uygular: tavana takılanlar sabitlenir,
    artan ağırlık serbest kalanlara orantılı dağıtılır."""
    w = w.astype(float).copy()
    sabit = pd.Series(False, index=w.index)
    for _ in range(50):
        degisti = False
        asan = (w > maks_h + 1e-12) & ~sabit
        if asan.any():
            w[asan] = maks_h
            sabit |= asan
            degisti = True
        for sek, grp in w.groupby(sektor):
            if grp.sum() > maks_s + 1e-12:
                w[grp.index] = grp * maks_s / grp.sum()
                sabit[grp.index] = True
                degisti = True
        kalan = 1 - w.sum()
        serbest = ~sabit
        if abs(kalan) > 1e-12 and serbest.any():
            w[serbest] += kalan * w[serbest] / w[serbest].sum()
            degisti = True
        if not degisti:
            break
    return w / w.sum() if not serbest.any() else w


def model_portfoy(t, rejim, n=MODEL_N):
    """Bileşik skorla ilk n hisse; ağırlık ∝ 1/oynaklık; hisse ve sektör tavanı."""
    u = t[(t["tl_hacim20"] >= MIN_LIKIT_MTL * 1e6) & t["oynaklik"].notna()].copy()
    if u.empty:
        return pd.DataFrame()
    u["skor"] = bilesik_skor(u, rejim)
    secim, sektor_say = [], {}
    sektor_limit = max(2, int(np.ceil(n * MAKS_SEKTOR)))
    for h, r in u.sort_values("skor", ascending=False).iterrows():
        if sektor_say.get(r["sektor"], 0) >= sektor_limit:
            continue
        secim.append(h)
        sektor_say[r["sektor"]] = sektor_say.get(r["sektor"], 0) + 1
        if len(secim) >= n:
            break
    m = u.loc[secim].copy()
    w = 1 / m["oynaklik"].clip(lower=0.15)
    w = _tavanla(w / w.sum(), m["sektor"])
    m["agirlik"] = w
    return m.sort_values("agirlik", ascending=False)


def faktor_kaniti(veri, endeks, ufuk=20, isinma=260, min_kesit=30):
    """Fiyat-tabanlı faktörlerin (momentum, düşük oynaklık) geçmişte 20g ileri getiriyle
    kesitsel IC'si — örtüşmesiz, point-in-time. Temel faktörlerin geçmiş verisi olmadığı için
    yalnızca bunlar sınanabilir; dürüstçe raporlanır."""
    kap = pd.DataFrame({s: d["close"] for s, d in veri.items()})
    if kap.shape[1] < min_kesit or len(kap) < isinma + ufuk + 20:
        return None
    lr = np.log(kap).diff()
    mom = kap.shift(21) / kap.shift(252) - 1
    vol = lr.rolling(GUN_YIL, min_periods=120).std()
    fwd = kap.shift(-ufuk) / kap - 1
    e = endeks.reindex(kap.index).ffill()
    fwd = fwd.sub(e.shift(-ufuk) / e - 1, axis=0)
    ciro = (kap * pd.DataFrame({s: d["volume"] for s, d in veri.items()})).rolling(20).mean()
    likit = ciro.rank(axis=1, pct=True) >= 0.5   # point-in-time: o günün en likit yarısı
    sonuc = {"momentum": [], "dusuk_oynaklik": []}
    for t in kap.index[isinma::ufuk]:
        if t not in fwd.index or fwd.loc[t].isna().all():
            continue
        m = likit.loc[t] & fwd.loc[t].notna()
        if m.sum() < min_kesit:
            continue
        f = fwd.loc[t][m].rank()
        for ad, x in (("momentum", mom.loc[t][m]), ("dusuk_oynaklik", -vol.loc[t][m])):
            if x.notna().sum() >= min_kesit:
                sonuc[ad].append(x.rank().corr(f))
    out = {}
    for ad, ic in sonuc.items():
        ic = np.array([v for v in ic if pd.notna(v)])
        if len(ic) >= 8:
            out[ad] = {"donem": len(ic), "ic_ort": round(float(ic.mean()), 3),
                       "t": round(float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))), 2),
                       "pozitif_%": round(float((ic > 0).mean() * 100), 0)}
    return out


# ============================================================ 3) RİSK — portföy
def portfoy_oku(elle=None, plan_yol=PLAN):
    """{hisse: adet}. Öncelik: elle verilen > yatirim_plani.json işlemleri."""
    if elle:
        p = {}
        for parca in str(elle).replace(";", ",").split(","):
            if ":" in parca:
                h, a = parca.split(":", 1)
                p[h.strip().upper()] = p.get(h.strip().upper(), 0) + float(a)
        return {h: a for h, a in p.items() if a > 0}, "elle"
    try:
        with open(plan_yol, encoding="utf-8") as f:
            plan = json.load(f)
        p = {}
        for i in plan.get("islemler", []):
            isaret = -1 if str(i.get("tip", "alis")).lower().startswith("sat") else 1
            p[i["hisse"].upper()] = p.get(i["hisse"].upper(), 0) + isaret * float(i["adet"])
        p = {h: a for h, a in p.items() if a > 0}
        if p:
            return p, "plan"
    except Exception:  # noqa: BLE001
        pass
    return {}, None


def getiri_matrisi(veri, semboller, gun=500):
    kap = pd.DataFrame({s: veri[s]["close"] for s in semboller if s in veri}).tail(gun + 1)
    return np.log(kap.ffill(limit=3)).diff().dropna(how="all").fillna(0)


def risk_analizi(agirlik, deger_tl, veri, makro, adv_tl):
    """agirlik: pd.Series (toplam 1). deger_tl: portföy değeri."""
    s = list(agirlik.index)
    R = getiri_matrisi(veri, s)
    w = agirlik.reindex(R.columns).fillna(0).values
    S = R.cov().values
    # basit büzülme (Ledoit-Wolf benzeri, hedef = köşegen): tahmin gürültüsünü azaltır
    S = 0.8 * S + 0.2 * np.diag(np.diag(S))
    var_p = float(w @ S @ w)
    vol_yil = np.sqrt(var_p * GUN_YIL)
    rc = w * (S @ w) / var_p if var_p > 0 else w * 0
    rp = R.values @ w
    r21 = pd.Series(rp).rolling(21).sum().dropna()
    var95 = -np.quantile(r21, 0.05) if len(r21) > 30 else np.nan
    cvar95 = -r21[r21 <= np.quantile(r21, 0.05)].mean() if len(r21) > 30 else np.nan
    x = makro["xu100"]["close"]
    xr = np.log(x).diff().reindex(R.index).fillna(0)
    beta = float(np.cov(rp, xr)[0, 1] / xr.var()) if xr.var() > 0 else np.nan
    yol = np.exp(np.cumsum(rp))
    mdd = float((yol / np.maximum.accumulate(yol) - 1).min())
    etkin = float(1 / np.sum(rc ** 2)) if np.sum(rc ** 2) > 0 else np.nan
    C = R.corr()
    ciftler = []
    for i, a in enumerate(C.columns):
        for b in C.columns[i + 1:]:
            if C.loc[a, b] >= 0.75:
                ciftler.append((a, b, round(float(C.loc[a, b]), 2)))
    tablo = []
    for i, h in enumerate(R.columns):
        poz = w[i] * deger_tl
        adv = adv_tl.get(h, np.nan)
        tablo.append({"hisse": h, "agirlik_%": round(w[i] * 100, 1),
                      "risk_katki_%": round(rc[i] * 100, 1),
                      "oynaklik_%": round(float(R[h].std() * np.sqrt(GUN_YIL) * 100), 1),
                      "deger_tl": round(poz, 0),
                      "cikis_gun": round(poz / (0.2 * adv), 2) if adv and adv > 0 else np.nan})
    return {"vol_yil_%": round(vol_yil * 100, 1),
            "var95_1ay_%": round(var95 * 100, 1), "cvar95_1ay_%": round(cvar95 * 100, 1),
            "var95_1ay_tl": round(var95 * deger_tl, 0), "beta": round(beta, 2),
            "en_kotu_dusus_%": round(mdd * 100, 1), "etkin_bahis": round(etkin, 1),
            "hisse_sayisi": len(s), "korelasyon_ciftleri": ciftler,
            "tablo": sorted(tablo, key=lambda r: -r["risk_katki_%"]), "_rp": rp, "_idx": R.index}


# ============================================================ 4) SENARYO
def senaryo_analizi(agirlik, deger_tl, veri, makro):
    R = getiri_matrisi(veri, list(agirlik.index), gun=500)
    w = agirlik.reindex(R.columns).fillna(0)
    out = []
    for ad, surucu, sok in SENARYOLAR:
        if surucu not in makro:
            continue
        f = np.log(makro[surucu]["close"]).diff().reindex(R.index).fillna(0)
        if f.var() <= 0:
            continue
        betalar = R.apply(lambda col, f=f: np.cov(col, f)[0, 1] / f.var())
        etki = betalar * np.log1p(sok)
        p = float(np.expm1((w * etki).sum()))
        en_kotu = etki.idxmin()
        out.append({"senaryo": ad, "portfoy_%": round(p * 100, 1), "tl": round(p * deger_tl, 0),
                    "en_cok_etkilenen": f"{en_kotu} %{_f(np.expm1(etki[en_kotu]) * 100)}"})
    # tarihsel: endeksin en kötü 20 günü → portföyün aynı penceredeki gerçek getirisi
    x = makro["xu100"]["close"].reindex(R.index).ffill()
    x20 = (x / x.shift(20) - 1).dropna()
    if len(x20):
        bit = x20.idxmin()
        bas_i = R.index.get_loc(bit) - 20
        if bas_i >= 0:
            p = float(np.expm1((R.iloc[bas_i + 1: R.index.get_loc(bit) + 1] * w).sum(axis=1).sum()))
            out.append({"senaryo": f"Tarihsel en kötü 20 gün ({R.index[bas_i].date()} → {bit.date()}, "
                                   f"XU100 %{_f(x20.min() * 100)})",
                        "portfoy_%": round(p * 100, 1), "tl": round(p * deger_tl, 0), "en_cok_etkilenen": ""})
    return out


# ============================================================ 5) EKSTRA — katkı, uyarılar, karne
def katki_dagit(mevcut_tl, hedef_w, katki, rejim, fiyat):
    """Aylık katkıyı hedef ağırlığın altında kalanlara dağıtır; rejime göre bir kısmı nakit bekler."""
    yatir = katki * REJIM_YATIRIM.get(rejim, 0.75)
    toplam = sum(mevcut_tl.values()) + yatir
    eksik = {h: max(hedef_w[h] * toplam - mevcut_tl.get(h, 0), 0) for h in hedef_w}
    te = sum(eksik.values())
    if te <= 0:
        dag = {h: yatir * hedef_w[h] for h in hedef_w}
    else:
        dag = {h: yatir * e / te for h, e in eksik.items()}
    sat = []
    for h, tl in sorted(dag.items(), key=lambda x: -x[1]):
        if tl < 500:
            continue
        px = fiyat.get(h)
        sat.append({"hisse": h, "tutar_tl": round(tl, 0), "fiyat": round(px, 2) if px else None,
                    "lot": int(tl // px) if px else None})
    return {"yatirilacak_tl": round(yatir, 0), "nakit_bekleyen_tl": round(katki - yatir, 0), "liste": sat}


def uyarilar(risk, senaryo, rejim):
    u = []
    for r in risk["tablo"]:
        if r["agirlik_%"] > 25:
            u.append(f"🔴 {r['hisse']} tek başına portföyün %{_f(r['agirlik_%'])} kadarı — tek hisse yoğunluğu yüksek (sınır %25).")
        if r["risk_katki_%"] > 1.6 * r["agirlik_%"] and r["risk_katki_%"] > 15:
            u.append(f"🟠 {r['hisse']}: ağırlık %{_f(r['agirlik_%'])}, ama risk payı %{_f(r['risk_katki_%'])}.")
        if pd.notna(r["cikis_gun"]) and r["cikis_gun"] > 1:
            u.append(f"🟠 {r['hisse']} pozisyonundan çıkmak ~{_f(r['cikis_gun'])} gün sürer (likidite).")
    if pd.notna(risk["etkin_bahis"]) and risk["etkin_bahis"] < 4 and risk["hisse_sayisi"] >= 5:
        u.append(f"🟠 {risk['hisse_sayisi']} hisse var ama etkin bahis sayısı {_f(risk['etkin_bahis'])} — "
                 "hisseler birlikte hareket ediyor, çeşitlendirme zayıf.")
    for a, b, c in risk["korelasyon_ciftleri"][:3]:
        u.append(f"🟡 {a} ile {b} korelasyonu {_f(c, 2)} — neredeyse aynı bahis.")
    kotu = min(senaryo, key=lambda x: x["portfoy_%"]) if senaryo else None
    if kotu and kotu["portfoy_%"] < -20:
        u.append(f"🔴 En kötü senaryoda ({kotu['senaryo']}) kayıp %{_f(-kotu['portfoy_%'])}.")
    if rejim == "RİSK-OFF":
        u.append("🔴 Rejim RİSK-OFF: bu ayın katkısının yalnızca %40'ı piyasaya giriyor.")
    return u


def model_karne(model, bugun, veri, endeks, ufuk_gun=20):
    """Model portföyü haftalık kaydet; 20+ gün önceki kayıtların gerçekleşen getirisini ölç."""
    g = _csv_oku(MODEL_GECMIS)
    if len(model):
        if len(g):
            g = g[g["tarih"] != str(bugun)]
        yeni = model[["agirlik"]].reset_index().rename(columns={"index": "hisse"})
        yeni = yeni.rename(columns={yeni.columns[0]: "hisse"}).assign(tarih=str(bugun))
        yeni["fiyat"] = [float(veri[h]["close"].iloc[-1]) if h in veri else np.nan for h in yeni["hisse"]]
        g = pd.concat([g, yeni[["tarih", "hisse", "agirlik", "fiyat"]]])
        g.to_csv(MODEL_GECMIS, index=False)
    sonuc = []
    for t, grp in g.groupby("tarih") if len(g) else []:
        t0 = pd.Timestamp(t)
        if (pd.Timestamp(bugun) - t0).days < ufuk_gun * 7 / 5:
            continue
        r = 0.0
        for _, x in grp.iterrows():
            d = veri.get(x["hisse"])
            if d is None or pd.isna(x["fiyat"]) or x["fiyat"] <= 0:
                continue
            r += x["agirlik"] * (d["close"].iloc[-1] / x["fiyat"] - 1)
        e = endeks[endeks.index <= t0]
        er = endeks.iloc[-1] / e.iloc[-1] - 1 if len(e) else np.nan
        sonuc.append({"tarih": t, "model_%": round(r * 100, 1), "xu100_%": round(er * 100, 1),
                      "fark_%": round((r - er) * 100, 1)})
    return sonuc


# ============================================================ ÇALIŞTIR
def calistir(haftalik=False, rapor_yolu="aladdin.md", elle_portfoy=None):
    import balina_motoru as bm  # noqa: PLC0415
    os.makedirs(KLASOR, exist_ok=True)
    bugun = _tr_bugun()

    print("Makro veriler…")
    makro = yarim_bar_at(makro_indir())
    rj = bm.rejim_tablosu(makro["xu100"], makro["usdtry"], makro.get("eem", makro["xu100"]),
                          makro.get("tur", makro["xu100"]))
    son_rj = rj.dropna(subset=["xu100_usd"]).iloc[-1]
    rejim = str(son_rj["rejim"])

    print("BIST evreni…")
    evren = evren_tablosu()
    evren["likit_mtl"] = evren["close"] * evren["average_volume_10d_calc"] / 1e6
    portfoy, kaynak = portfoy_oku(elle_portfoy)
    secim = set(evren[evren["likit_mtl"] >= 30].index) | set(portfoy)

    print("TUR sepeti…")
    sk, sepet = tur_sepet_cek()
    if sepet is not None:
        sepet = sepet[sepet["hisse"].isin(evren.index)]
        secim |= set(sepet["hisse"])
    sepet_g = tur_sepet_kaydet(bugun, sepet)

    print(f"Hisseler ({len(secim)})…")
    veri = yarim_bar_at(hisse_indir(sorted(secim)))
    endeks = makro["xu100"]["close"]

    iz = iz_analizi(makro, sepet, sepet_g, veri)
    iz["kaynak"] = sk
    iz["msci"] = msci_takvim(bugun)

    print("Faktörler ve model portföy…")
    ft = faktor_tablosu(evren, veri)
    model = model_portfoy(ft, rejim)

    # analiz edilecek portföy: seninki; yoksa model portföy (100.000 TL varsayımı)
    fiyat = {h: float(d["close"].iloc[-1]) for h, d in veri.items()}
    if portfoy:
        deger = {h: a * fiyat[h] for h, a in portfoy.items() if h in fiyat}
        eksik = [h for h in portfoy if h not in fiyat]
        toplam = sum(deger.values())
        agirlik = pd.Series(deger) / toplam
        analiz_adi = "Senin portföyün"
    else:
        eksik = []
        toplam = 100_000.0
        agirlik = model["agirlik"] if len(model) else pd.Series(dtype=float)
        deger = {h: w * toplam for h, w in agirlik.items()}
        analiz_adi = "Model portföy (portföyün henüz girilmedi — 100.000 TL varsayımı)"
    adv = {h: float((d["close"] * d["volume"]).tail(20).mean()) for h, d in veri.items()}
    risk = risk_analizi(agirlik, toplam, veri, makro, adv) if len(agirlik) else None
    senaryo = senaryo_analizi(agirlik, toplam, veri, makro) if len(agirlik) else []

    plan = {}
    try:
        with open(PLAN, encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:  # noqa: BLE001
        pass
    katki_tl = float(plan.get("aylik_katki", 50000))
    hedef = plan.get("hedef") or {}
    hedef_w = ({h.upper(): float(v) for h, v in hedef.items()} if hedef
               else (model["agirlik"].to_dict() if len(model) else {}))
    hs = sum(hedef_w.values()) or 1
    hedef_w = {h: v / hs for h, v in hedef_w.items()}
    katki = katki_dagit(deger if portfoy else {}, hedef_w, katki_tl, rejim, fiyat)
    katki["hedef_kaynak"] = "senin hedef ağırlıkların" if hedef else "model portföy"

    uyari = uyarilar(risk, senaryo, rejim) if risk else []
    onceki = {}
    try:
        with open(PANEL, encoding="utf-8") as f:
            onceki = json.load(f)
    except Exception:  # noqa: BLE001
        pass
    # günlük çalışmada haftalık bölümler (kanıt, karne) bir önceki haftalıktan taşınır
    kanit = faktor_kaniti(veri, endeks) if haftalik else onceki.get("faktor_kaniti")
    karne = model_karne(model, bugun, veri, endeks) if haftalik else onceki.get("model_karne", [])

    panel = {
        "guncelleme": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "tarih": str(bugun),
        "rejim": {"ad": rejim, "skor": int(son_rj["skor"]),
                  "bilesenler": {"Dolar bazlı trend": int(son_rj["s_trend"]),
                                 "Gelişen piyasalara göre güç": int(son_rj["s_goreli"]),
                                 "BlackRock TUR akışı": int(son_rj["s_tur_akis"]),
                                 "Kur stresi": int(son_rj["s_kur"])},
                  "gecmis": [{"tarih": str(i.date()), "xu100_usd": round(float(v), 4), "skor": int(s)}
                             for i, v, s in zip(rj.index[-250:], rj["xu100_usd"].tail(250),
                                                rj["skor"].tail(250)) if pd.notna(v)]},
        "iz": iz,
        "faktor_agirlik": REJIM_FAKTOR_W[rejim],
        "model": [{"hisse": h, "sektor": str(r["sektor"]), "agirlik_%": round(r["agirlik"] * 100, 1),
                   "skor": round(float(r["skor"]), 2), "fk": None if pd.isna(r["fk"]) else round(float(r["fk"]), 1),
                   "roe": None if pd.isna(r["roe"]) else round(float(r["roe"]), 1),
                   "oynaklik_%": round(float(r["oynaklik"]) * 100, 1)}
                  for h, r in model.iterrows()],
        "analiz_adi": analiz_adi, "portfoy_kaynak": kaynak, "portfoy_deger_tl": round(toplam, 0),
        "eksik_veri": eksik,
        "risk": {k: v for k, v in (risk or {}).items() if not k.startswith("_")},
        "senaryo": senaryo, "katki": katki, "uyarilar": uyari,
        "faktor_kaniti": kanit, "model_karne": karne,
    }
    with open(PANEL, "w", encoding="utf-8") as f:
        json.dump(panel, f, ensure_ascii=False, indent=1, default=lambda o: None)
    md = rapor_md(panel, haftalik)
    with open(rapor_yolu, "w", encoding="utf-8") as f:
        f.write(md)
    acil = any(x.startswith("🔴") for x in uyari) and bool(portfoy)
    _gh_cikti("rejim", rejim)
    _gh_cikti("acil", "true" if acil else "false")
    print(md)
    return panel


def _gh_cikti(ad, deger):
    yol = os.environ.get("GITHUB_OUTPUT")
    if yol:
        with open(yol, "a", encoding="utf-8") as f:
            f.write(f"{ad}={deger}\n")


# ============================================================ RAPOR (mail)
REJIM_ACIKLAMA = {"RİSK-ON": "🟢 Büyük para risk alıyor.", "NÖTR": "🟡 Büyük para kararsız.",
                  "RİSK-OFF": "🔴 Büyük para riskten kaçıyor."}


def rapor_md(p, haftalik):
    L = [f"# 🧭 Mini-Aladdin — {p['tarih']}", ""]
    r = p["rejim"]
    L += [f"## 1 · Rejim: **{r['ad']}** ({r['skor']:+d}/4) — {REJIM_ACIKLAMA[r['ad']]}",
          " · ".join(f"{k} {v:+d}" for k, v in r["bilesenler"].items()), ""]

    iz = p["iz"]
    L.append("## 2 · BlackRock'ın izi")
    sat = []
    if "tur_cmf20" in iz:
        sat.append(f"TUR ETF para akışı (CMF20) **{_f(iz['tur_cmf20'], 3)}**, 20g **%{_f(iz.get('tur_20g_%'))}**, "
                   f"EEM'e göre 20g **%{_f(iz.get('tur_eem_20g_%'))}**, işlem hacmi z **{_f(iz.get('tur_hacim_z'), 2)}**")
    if iz.get("msci"):
        m = iz["msci"]
        sat.append(f"Sonraki MSCI gözden geçirmesi: duyuru ~{m['duyuru_yaklasik']}, yürürlük **{m['yururluk']}** "
                   f"({m['gun_kaldi']} gün) — pasif fonlar o gün kapanışta alım/satım yapar.")
    if iz.get("sepet"):
        sat.append(f"BlackRock TUR sepeti ({iz.get('kaynak')}), en büyük 10: " + ", ".join(
            f"{x['hisse']} %{_f(x['agirlik'])} (20g %{_f(x['getiri_20g_%'])})" for x in iz["sepet"][:10]))
    else:
        sat.append("BlackRock TUR sepeti bu çalışmada alınamadı (kaynaklar yanıt vermedi).")
    if iz.get("artan"):
        sat.append("Ağırlığı artan: " + ", ".join(f"{k} +{_f(v, 2)}p" for k, v in iz["artan"].items()))
    if iz.get("azalan"):
        sat.append("Ağırlığı azalan: " + ", ".join(f"{k} {_f(v, 2)}p" for k, v in iz["azalan"].items()))
    L += [f"- {s}" for s in sat] + [""]

    L.append("## 3 · Onun gibi düşün — model portföy")
    L.append("Faktör ağırlıkları (rejime göre): " + ", ".join(
        f"{FAKTOR_AD[k]} %{int(v * 100)}" for k, v in p["faktor_agirlik"].items()))
    if p["model"]:
        L += ["", "| Hisse | Sektör | Ağırlık | F/K | ROE | Oynaklık |", "|---|---|---|---|---|---|"]
        for x in p["model"]:
            L.append(f"| **{x['hisse']}** | {x['sektor']} | %{_f(x['agirlik_%'])} | {_f(x['fk'])} | "
                     f"{_f(x['roe'])} | %{_f(x['oynaklik_%'])} |")
    L.append("")

    L.append(f"## 4 · Risk röntgeni — {p['analiz_adi']}")
    rk = p["risk"]
    if rk:
        L.append(f"Değer **{_f(p['portfoy_deger_tl'], 0)} TL** · yıllık oynaklık **%{_f(rk['vol_yil_%'])}** · "
                 f"1 aylık %95 VaR **%{_f(rk['var95_1ay_%'])}** (≈{_f(rk['var95_1ay_tl'], 0)} TL) · "
                 f"CVaR **%{_f(rk['cvar95_1ay_%'])}** · beta **{_f(rk['beta'], 2)}** · "
                 f"2 yılın en kötü düşüşü **%{_f(-rk['en_kotu_dusus_%'])}** · etkin bahis **{_f(rk['etkin_bahis'])}** / {rk['hisse_sayisi']} hisse")
        L += ["", "| Hisse | Ağırlık | Risk katkısı | Oynaklık | Çıkış (gün) |", "|---|---|---|---|---|"]
        for x in rk["tablo"]:
            L.append(f"| {x['hisse']} | %{_f(x['agirlik_%'])} | **%{_f(x['risk_katki_%'])}** | "
                     f"%{_f(x['oynaklik_%'])} | {_f(x['cikis_gun'], 2)} |")
    if p["eksik_veri"]:
        L.append(f"Verisi alınamayan: {', '.join(p['eksik_veri'])}")
    L.append("")

    L.append("## 5 · Kriz provası")
    if p["senaryo"]:
        L += ["| Senaryo | Portföy | TL | En çok etkilenen |", "|---|---|---|---|"]
        for s in p["senaryo"]:
            L.append(f"| {s['senaryo']} | **%{_f(s['portfoy_%'])}** | {_f(s['tl'], 0)} | {s['en_cok_etkilenen']} |")
    L.append("")

    k = p["katki"]
    L.append(f"## 6 · Bu ayın katkısı — {_f(k['yatirilacak_tl'], 0)} TL piyasaya, "
             f"{_f(k['nakit_bekleyen_tl'], 0)} TL nakitte bekler ({k['hedef_kaynak']})")
    if k["liste"]:
        L += ["| Hisse | Tutar TL | Fiyat | ≈ Lot |", "|---|---|---|---|"]
        for x in k["liste"]:
            L.append(f"| {x['hisse']} | {_f(x['tutar_tl'], 0)} | {_f(x['fiyat'], 2)} | {x['lot']} |")
    L.append("")

    if p["uyarilar"]:
        L += ["## ⚠️ Uyarılar"] + [f"- {u}" for u in p["uyarilar"]] + [""]

    if haftalik:
        L.append("## 7 · Kanıt — bu faktörler BIST'te gerçekten çalışıyor mu?")
        fk = p.get("faktor_kaniti")
        if fk:
            L += ["| Faktör | Dönem | Ort. IC | t | IC>0 oranı |", "|---|---|---|---|---|"]
            for ad, x in fk.items():
                L.append(f"| {FAKTOR_AD[ad]} | {x['donem']} | {_f(x['ic_ort'], 3)} | {_f(x['t'], 2)} | %{_f(x['pozitif_%'], 0)} |")
            L.append("_Değer ve kalitenin geçmiş verisi olmadığından yalnız fiyat faktörleri sınanabiliyor; "
                     "|t| < 2 olan faktör kanıtlanmış sayılmaz._")
        else:
            L.append("Yeterli veri yok.")
        L.append("")
        L.append("## 8 · Model portföy karnesi (kaydedildiği günden bugüne, XU100'e karşı)")
        if p["model_karne"]:
            L += ["| Kayıt | Model | XU100 | Fark |", "|---|---|---|---|"]
            for x in p["model_karne"][-8:]:
                L.append(f"| {x['tarih']} | %{_f(x['model_%'])} | %{_f(x['xu100_%'])} | **%{_f(x['fark_%'])}** |")
        else:
            L.append("Henüz 4 haftalık kayıt yok — her pazar kaydediliyor.")
        L.append("")
    if p["portfoy_kaynak"] is None:
        L.append("💡 Gerçek portföyünü görmek için `data/yatirim_plani.json` → `islemler` alanına "
                 "alımlarını gir ya da Actions'ta `portfoy` kutusuna `THYAO:100,ASELS:50` yaz.")
    L += ["", "_Bilgi amaçlıdır, yatırım tavsiyesi değildir. Kararlar yatırımcıya aittir._"]
    return "\n".join(L)


# ============================================================ SELFTEST
def _sent(n, rng, drift=0.0003, vol=0.02, base=100.0, idx=None):
    c = base * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    o = np.r_[base, c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                         "volume": rng.lognormal(16, 0.4, n)}, index=idx)


def selftest():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2023-06-01", periods=800)
    makro = {k: _sent(800, rng, idx=idx) for k in MAKRO}
    # ortak faktörlü hisseler: piyasa + sektör
    pz = np.log(makro["xu100"]["close"]).diff().fillna(0).values
    veri = {}
    for i in range(60):
        b = 0.5 + rng.random()
        r = b * pz + rng.normal(0, 0.015, 800)
        c = 50 * np.exp(np.cumsum(r))
        d = _sent(800, rng, idx=idx)
        d["close"] = c
        d["open"], d["high"], d["low"] = c * 0.999, c * 1.01, c * 0.99
        veri[f"H{i:02d}"] = d
    evren = pd.DataFrame({"sector": [["Finans", "Sanayi", "Enerji", "Perakende"][i % 4] for i in range(60)],
                          "price_earnings_ttm": rng.uniform(-5, 30, 60), "price_book_fq": rng.uniform(0.5, 5, 60),
                          "return_on_equity": rng.uniform(-10, 40, 60), "market_cap_basic": rng.uniform(1e9, 5e11, 60)},
                         index=list(veri))
    ft = faktor_tablosu(evren, veri)
    assert set(FAKTORLER) <= set(ft.columns)
    m = model_portfoy(ft, "NÖTR")
    assert 8 <= len(m) <= MODEL_N and abs(m["agirlik"].sum() - 1) < 1e-6, (len(m), m["agirlik"].sum())
    assert m["agirlik"].max() <= MAKS_HISSE + 1e-6
    assert m.groupby("sektor")["agirlik"].sum().max() <= MAKS_SEKTOR + 1e-6

    adv = {h: 1e9 for h in veri}
    rk = risk_analizi(m["agirlik"], 100_000, veri, makro, adv)
    assert abs(sum(x["risk_katki_%"] for x in rk["tablo"]) - 100) < 1.0, "risk katkıları toplamı 100"
    assert 0 < rk["var95_1ay_%"] < 60 and rk["cvar95_1ay_%"] >= rk["var95_1ay_%"]
    assert 0.4 < rk["beta"] < 1.6, rk["beta"]
    # tek hisseye yığılmış portföy daha az etkin bahis
    yigin = pd.Series({"H00": 0.9, "H01": 0.1})
    assert risk_analizi(yigin, 1e5, veri, makro, adv)["etkin_bahis"] < rk["etkin_bahis"]

    sn = senaryo_analizi(m["agirlik"], 100_000, veri, makro)
    bist = next(s for s in sn if s["senaryo"].startswith("Eylül"))
    assert -30 < bist["portfoy_%"] < -5, bist   # beta ~1 → ~ -%17
    katki = katki_dagit({"H00": 50_000}, {"H00": 0.5, "H01": 0.5}, 50_000, "NÖTR", {"H00": 10, "H01": 20})
    assert katki["yatirilacak_tl"] == 37_500 and katki["liste"][0]["hisse"] == "H01"
    p, k = portfoy_oku("thyao:100, asels:50")
    assert p == {"THYAO": 100, "ASELS": 50} and k == "elle"
    assert msci_takvim(date(2026, 12, 14))["yururluk"] == "2027-02-26"
    fk = faktor_kaniti(veri, makro["xu100"]["close"], min_kesit=20)
    assert fk and "momentum" in fk
    # ileri bakma: son 30 barı değiştirmek önceki fiyat faktörlerini değiştirmemeli
    d = veri["H05"].copy()
    a = fiyat_faktorleri(d.iloc[:-30])
    d.iloc[-30:] *= 5
    assert a == fiyat_faktorleri(d.iloc[:-30])
    md = rapor_md({"tarih": "2026-12-14", "rejim": {"ad": "NÖTR", "skor": 0, "bilesenler": {"a": 1}},
                   "iz": {"msci": msci_takvim(date(2026, 12, 14))}, "faktor_agirlik": REJIM_FAKTOR_W["NÖTR"],
                   "model": [], "analiz_adi": "x", "risk": {k: v for k, v in rk.items() if not k.startswith("_")},
                   "portfoy_deger_tl": 1e5, "eksik_veri": [], "senaryo": sn, "katki": {**katki, "hedef_kaynak": "x"},
                   "uyarilar": uyarilar(rk, sn, "RİSK-OFF"), "faktor_kaniti": fk, "model_karne": [],
                   "portfoy_kaynak": None}, True)
    assert "Kriz provası" in md and "RİSK-OFF" in md
    print(md[:1500])
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gunluk", action="store_true")
    ap.add_argument("--haftalik", action="store_true")
    ap.add_argument("--portfoy", default=os.environ.get("PORTFOY") or None)
    ap.add_argument("--rapor", default="aladdin.md")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gunluk or a.haftalik:
        calistir(haftalik=a.haftalik, rapor_yolu=a.rapor, elle_portfoy=a.portfoy)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
