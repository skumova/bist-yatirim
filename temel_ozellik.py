"""
TEMEL + SEKTÖR ÖZELLİKLERİ — bilanço verisini laboratuvarın kullanabileceği günlük panellere çevirir
==================================================================================================

Kaynak: temel_veri.py'nin topladığı data/temel/ (İş Yatırım mali tablolar + günlük piyasa değeri,
TradingView sektör eşlemesi).

GELECEĞİ GÖRMEME KURALI (point-in-time)
---------------------------------------
* Bir çeyreğin rakamı ancak YAYIN GECİKMESİ dolduktan sonra kullanılır:
  Mart/Haziran/Eylül çeyrekleri → çeyrek sonu + 75 gün, yıl sonu (Aralık) → + 100 gün.
  (SPK azami süreleri; erken açıklayan şirket için bile bu tarihten önce kullanılmaz.)
* Bilanço 250 günden eskiyse (yeni rapor gelmemiş) özellik boş kalır.
* Gelir tablosu kalemleri kümülatif (yılbaşından beri) gelir; çeyreklik değere çevrilip son
  4 çeyrek toplanır (TTM = son 12 ay).

ÖZELLİKLER (işareti laboratuvar kendisi öğrenir; burada iyi/kötü varsayımı yok)
* kazanc_getirisi   : son 12 ay ana ortaklık net kârı / piyasa değeri (1 / F/K)
* defter_piyasa     : ana ortaklık özkaynağı / piyasa değeri (1 / PD/DD)
* satis_piyasa      : son 12 ay satış / piyasa değeri (bankada faaliyet geliri)
* ozkaynak_karlilik : son 12 ay net kâr / ortalama özkaynak (ROE)
* kar_buyume        : son 12 ay net kârındaki yıllık değişim / özkaynak
* ceyrek_kar_ivme   : son çeyrek net kârı − geçen yılın aynı çeyreği, / özkaynak
* satis_buyume      : son 12 ay satış yıllık büyümesi
* brut_marj         : son 12 ay brüt kâr / satış (banka hariç)
* marj_iyilesme     : faaliyet kâr marjının yıllık değişimi (banka hariç)
* net_borc_ozkaynak : (finansal borç − nakit) / özkaynak (banka hariç)
* tahakkuk          : (net kâr − işletme nakit akışı) / toplam varlık (kâr kalitesi; banka hariç)
* sektor_mom_63     : hissenin sektörünün 3 aylık ortalama getirisi (sektör rotasyonu)
* sektor_mom_126    : sektörün 6 aylık ortalama getirisi
* sektor_ici_goreli : hissenin 3 aylık getirisi − sektör ortalaması (sektörüne göre güç)
* sektor_ici_ucuzluk: kazanç getirisi − sektör medyanı (sektörüne göre ucuzluk)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

TEMEL = "data/temel"
MALI = f"{TEMEL}/mali"
GUNLUK = f"{TEMEL}/gunluk"
SEKTOR = f"{TEMEL}/sektor.csv"
GECIKME = {3: 75, 6: 75, 9: 75, 12: 100}
EN_ESKI_GUN = 250

ACIKLAMA_TEMEL = {
    "kazanc_getirisi": "kazanç getirisi (1/F/K, son 12 ay)",
    "defter_piyasa": "defter/piyasa (1/PD/DD)",
    "satis_piyasa": "satış/piyasa değeri",
    "ozkaynak_karlilik": "özkaynak kârlılığı (ROE, son 12 ay)",
    "kar_buyume": "12 aylık net kâr değişimi / özkaynak",
    "ceyrek_kar_ivme": "son çeyrek kârı − geçen yıl aynı çeyrek",
    "satis_buyume": "12 aylık satış büyümesi",
    "brut_marj": "brüt kâr marjı",
    "marj_iyilesme": "faaliyet marjı yıllık değişimi",
    "net_borc_ozkaynak": "net borç / özkaynak",
    "tahakkuk": "tahakkuk (kâr − nakit akışı) / varlık",
}
ACIKLAMA_SEKTOR = {
    "sektor_mom_63": "sektörün 3 aylık getirisi (rotasyon)",
    "sektor_mom_126": "sektörün 6 aylık getirisi (rotasyon)",
    "sektor_ici_goreli": "sektörüne göre 3 aylık güç",
    "sektor_ici_ucuzluk": "sektörüne göre kazanç getirisi",
}

# Kalem kodları (grup → ad → aday kodlar; ilk dolu olan alınır)
KALEM = {
    "XI_29": {"kar": ["3Z", "3L"], "ozk": ["2O", "2N"], "satis": ["3C"], "brut": ["3D"], "faaliyet": ["3DF"],
              "varlik": ["1BL"], "cfo": ["4C"], "borc_k": ["2AA"], "borc_u": ["2BA"], "nakit": ["1AA"]},
    "UFRS_K": {"kar": ["3ZA", "3Z"], "ozk": ["2O"], "satis": ["3CE"], "varlik": ["1Z"]},
}
AKIS = {"kar", "satis", "brut", "faaliyet", "cfo"}          # kümülatif gelir/nakit akışı kalemleri


def _oku_mali(kod: str) -> tuple[pd.DataFrame | None, str]:
    yol = f"{MALI}/{kod}.csv.gz"
    if not os.path.exists(yol):
        return None, ""
    d = pd.read_csv(yol, index_col=0)
    grup = d.columns[0].split(":", 1)[1] if d.columns[0].startswith("GRUP:") else ""
    d = d[[c for c in d.columns if c[:4].isdigit()]].apply(pd.to_numeric, errors="coerce")
    d.columns = pd.to_datetime([c.replace("/", "-") + "-01" for c in d.columns]) + pd.offsets.MonthEnd(0)
    return d, grup


def ceyreklik(kod: str) -> pd.DataFrame | None:
    """Bir hissenin çeyreklik ölçüleri (satır = çeyrek sonu) + 'yayin' tarihi."""
    d, grup = _oku_mali(kod)
    if d is None or grup not in KALEM:
        return None
    k = {}
    for ad, adaylar in KALEM[grup].items():
        s = None
        for c in adaylar:
            if c in d.index and d.loc[c].abs().sum() > 0:
                s = d.loc[c]
                break
        k[ad] = s if s is not None else pd.Series(np.nan, index=d.columns)
    q = pd.DataFrame(k)
    q = q[q[["kar", "ozk"]].notna().all(axis=1) & (q[["kar", "ozk"]].abs().sum(axis=1) > 0)]
    if len(q) < 5:
        return None
    for ad in AKIS & set(q.columns):                       # kümülatif → çeyreklik
        c = q[ad]
        onceki = c.shift(1).where(c.index.month != 3, 0.0)
        ardisik = (c.index.to_series().diff().dt.days.fillna(92) < 100).values | (c.index.month == 3)
        q[ad + "_c"] = (c - onceki).where(ardisik)
        q[ad + "_ttm"] = q[ad + "_c"].rolling(4, min_periods=4).sum()
    q["yayin"] = [t + pd.Timedelta(days=GECIKME[t.month]) for t in q.index]
    q["grup"] = grup
    return q


def _olcu(q: pd.DataFrame) -> pd.DataFrame:
    ozk = q["ozk"].where(q["ozk"] > 0)
    o = pd.DataFrame(index=q.index)
    o["kar_ttm"] = q["kar_ttm"]
    o["satis_ttm"] = q["satis_ttm"]
    o["ozk"] = ozk
    o["ozkaynak_karlilik"] = q["kar_ttm"] / ((ozk + ozk.shift(4)) / 2)
    o["kar_buyume"] = (q["kar_ttm"] - q["kar_ttm"].shift(4)) / ozk
    o["ceyrek_kar_ivme"] = (q["kar_c"] - q["kar_c"].shift(4)) / ozk
    o["satis_buyume"] = q["satis_ttm"] / q["satis_ttm"].shift(4).where(q["satis_ttm"].shift(4) > 0) - 1
    if q["grup"].iloc[0] == "XI_29":
        sat = q["satis_ttm"].where(q["satis_ttm"] > 0)
        o["brut_marj"] = q["brut_ttm"] / sat
        fm = q["faaliyet_ttm"] / sat
        o["marj_iyilesme"] = fm - fm.shift(4)
        o["net_borc_ozkaynak"] = (q["borc_k"].fillna(0) + q["borc_u"].fillna(0) - q["nakit"].fillna(0)) / ozk
        o["tahakkuk"] = (q["kar_ttm"] - q["cfo_ttm"]) / q["varlik"].where(q["varlik"] > 0)
    o["yayin"] = q["yayin"]
    return o


def _gunluge(o: pd.DataFrame, gunler: pd.DatetimeIndex) -> pd.DataFrame:
    """Çeyreklik ölçüleri yayın tarihinden itibaren günlük eksene yay (geleceği görmeden)."""
    o = o.sort_values("yayin").drop_duplicates("yayin", keep="last").set_index("yayin")
    o["_yas"] = o.index
    g = o.reindex(gunler.union(o.index)).ffill().reindex(gunler)
    eski = ((gunler.to_series() - g["_yas"]).dt.days > EN_ESKI_GUN).values
    g = g.drop(columns="_yas")
    g.loc[eski, :] = np.nan
    return g


def temel_paneller(idx: pd.DatetimeIndex, kolonlar, C: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Laboratuvarın günlük eksenine (idx × kolonlar) hizalı temel + sektör özellikleri."""
    gunler = pd.DatetimeIndex(idx).normalize()
    bos = pd.DataFrame(np.nan, index=idx, columns=kolonlar)
    cikti = {k: {} for k in ACIKLAMA_TEMEL}
    if os.path.isdir(MALI):
        for s in kolonlar:
            q = ceyreklik(s)
            if q is None:
                continue
            g = _gunluge(_olcu(q), gunler)
            yol = f"{GUNLUK}/{s}.csv.gz"
            if os.path.exists(yol):
                pd_ = pd.read_csv(yol, usecols=["tarih", "PD"], parse_dates=["tarih"]).dropna()
                pd_ = pd_.drop_duplicates("tarih").set_index("tarih")["PD"]
                pd_ = pd_.where(pd_ > 0).reindex(gunler.union(pd_.index)).ffill(limit=5).reindex(gunler)
                cikti["kazanc_getirisi"][s] = (g["kar_ttm"] / pd_).values
                cikti["defter_piyasa"][s] = (g["ozk"] / pd_).values
                cikti["satis_piyasa"][s] = (g["satis_ttm"] / pd_).values
            for k in ("ozkaynak_karlilik", "kar_buyume", "ceyrek_kar_ivme", "satis_buyume",
                      "brut_marj", "marj_iyilesme", "net_borc_ozkaynak", "tahakkuk"):
                if k in g:
                    cikti[k][s] = g[k].values
    F = {}
    for k, v in cikti.items():
        F[k] = pd.DataFrame(v, index=idx).reindex(columns=kolonlar) if v else bos.copy()
    # aşırı uçları kırp (oran özelliklerinde sıfıra yakın payda patlamaları)
    for k in F:
        lo, hi = F[k].quantile(0.01, axis=1), F[k].quantile(0.99, axis=1)
        F[k] = F[k].clip(lo, hi, axis=0)
    F.update(sektor_paneller(C, F["kazanc_getirisi"]) if C is not None else
             {k: bos.copy() for k in ACIKLAMA_SEKTOR})
    return F


def sektor_paneller(C: pd.DataFrame, kazanc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    bos = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in ACIKLAMA_SEKTOR}
    if not os.path.exists(SEKTOR):
        return bos
    sek = pd.read_csv(SEKTOR).drop_duplicates("kod").set_index("kod")["sektor"]
    sek = sek.reindex(C.columns)
    gecerli = sek.dropna()
    if gecerli.empty:
        return bos
    out = dict(bos)
    r63 = C / C.shift(63) - 1
    r126 = C / C.shift(126) - 1

    def sektor_ort(X: pd.DataFrame, fn="mean") -> pd.DataFrame:
        X = X[gecerli.index]
        g = X.T.groupby(gecerli).agg(fn).T                         # gün × sektör
        say = X.notna().T.groupby(gecerli).sum().T
        g = g.where(say >= 3)                                     # en az 3 hisseli sektör
        return pd.DataFrame({s: g[gecerli[s]] for s in gecerli.index}).reindex(index=C.index, columns=C.columns)

    s63 = sektor_ort(r63)
    out["sektor_mom_63"] = s63
    out["sektor_mom_126"] = sektor_ort(r126)
    out["sektor_ici_goreli"] = r63 - s63
    out["sektor_ici_ucuzluk"] = kazanc - sektor_ort(kazanc, "median")
    return out


if __name__ == "__main__":                                  # hızlı kontrol
    q = ceyreklik("THYAO")
    print(_olcu(q).tail(4).T)
    idx = pd.bdate_range("2024-01-01", "2026-12-24")
    F = temel_paneller(idx, ["THYAO", "AKBNK", "BIMAS", "ASELS"])
    for k, v in F.items():
        print(f"{k:20s}", v.iloc[-1].round(3).to_dict())
