"""
BIST İSTATİSTİK LABORATUVARI — kendini her hafta yeniden sınayan çok kriterli hisse seçimi
=========================================================================================

Soru: "Hangi ölçülebilir özellik, bir hissenin önümüzdeki 10 işlem gününde PİYASADAN
(eşit ağırlıklı likit BIST) daha iyi gideceğini önceden söyler?"

KURALLAR (önceden sabit — sonuca bakıp değiştirilmez)
-----------------------------------------------------
* Hedef      : ertesi açılıştan 10 işlem günü sonraki açılışa getiri − aynı gün likit evren
               ortalaması (fazla getiri). Nominal TL/enflasyon etkisi böylece düşülür.
* Özellikler : her biri t kapanışında yalnız t ve öncesini kullanır; her gün likit evren
               içinde 0–1 arası sıraya çevrilir (kesitsel). Liste: OZELLIKLER.
* Ölçüm      : Bilgi Katsayısı (IC) = özellik sırası ile fazla getiri sırası arasındaki
               Spearman korelasyonu. Örtüşmesin diye 10 günde bir tarih alınır.
* Öğren/Sına : tarihlerin ilk %60'ı ÖĞRENME, son %40'ı SINAV (model sınavı hiç görmez).
* Seçim      : öğrenmede çoklu test düzeltmesi (Benjamini-Hochberg, q=0,10) ile anlamlı
               çıkan özellikler, IC işaretiyle (+/−) alınır. Birleşik skor = eşit ağırlıklı
               ortalama (ağırlık uydurma yok → aşırı uyum riski düşük).
* Terfi      : SINAV döneminde (1) birleşik skorun IC t-istatistiği > 2, (2) en yüksek
               skorlu %10'luk dilimin maliyet sonrası fazla getirisi > 0, (3) permütasyon
               testi p < 0,05 → model AKTİF. Değilse ADAY (izleme).
* Döngü      : her cumartesi tüm veriyle baştan; ayrıca günlük yayınlanan seçimlerin
               (data/lab/yayin_gecmisi.csv) gerçekleşen 10 günlük sonuçları ölçülür.

Kullanım:
  python bist_lab.py --selftest
  python bist_lab.py --calistir --bar 1500     # gerçek veri → data/lab/model.json + rapor
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from bist_veri import CFG as BK, atr, cmf, likidite_maskesi, rsi, tech_cheapness, veri_getir
from temel_ozellik import ACIKLAMA_SEKTOR, ACIKLAMA_TEMEL, temel_paneller
import potansiyel as PT

UFUK = 10
MALIYET_GIDIS_DONUS = 0.0026
LAB = "data/lab"
MODEL = f"{LAB}/model.json"
RAPOR = f"{LAB}/lab_raporu.md"
DEFTER = f"{LAB}/yayin_gecmisi.csv"
MODEL_ADAY = f"{LAB}/model_aday.json"
DONDUR = f"{LAB}/dondur.json"


def dondurma() -> dict | None:
    """data/lab/dondur.json varsa ve bitiş tarihi geçmediyse deneme dönemi bilgisi."""
    if not os.path.exists(DONDUR):
        return None
    with open(DONDUR, encoding="utf-8") as fh:
        d = json.load(fh)
    return d if datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d") <= d["bitis"] else None

ACIKLAMA = {
    "mom_12_1": "12 ay momentum (son ay hariç)",
    "mom_6_1": "6 ay momentum (son ay hariç)",
    "mom_3": "3 ay getiri",
    "donus_5": "1 hafta geri dönüş (son 5 gün düşüş)",
    "donus_21": "1 ay geri dönüş (son 21 gün düşüş)",
    "dusuk_vol": "düşük oynaklık (63 gün)",
    "dusuk_beta": "düşük beta (126 gün, piyasaya duyarlılık)",
    "ozgun_vol": "düşük özgün oynaklık (piyasadan arındırılmış)",
    "carpiklik": "getiri çarpıklığı (63 gün)",
    "piyango": "düşük piyango etkisi (21 günün en büyük günlük getirisi)",
    "zirveye_yakin": "52 hafta zirvesine yakınlık",
    "dibe_uzak": "52 hafta dibinden uzaklık",
    "illikidite": "Amihud illikidite (21 gün)",
    "hacim_soku": "hacim şoku (5g / 63g ortalama hacim)",
    "ciro_trend": "TL hacim trendi (21g / 126g)",
    "rsi_14": "RSI 14",
    "cmf_20": "Chaikin para akışı 20",
    "ucuzluk": "teknik ucuzluk skoru (BANKER)",
    "trend_200": "EMA200'e uzaklık",
    "atr_yuzde": "ATR / fiyat",
    "gun_ici_guc": "kapanışın gün içi aralıktaki yeri (5g ort.)",
    "yukari_gun_orani": "son 21 günde yükselen gün oranı",
}
TEKNIK = list(ACIKLAMA)
ACIKLAMA.update(ACIKLAMA_TEMEL)
ACIKLAMA.update(ACIKLAMA_SEKTOR)
ACIKLAMA.update(PT.ACIKLAMA_TOPLAMA)
OZELLIKLER = list(ACIKLAMA)
GRUP = {k: ("Teknik" if k in TEKNIK else "Temel" if k in ACIKLAMA_TEMEL else "Sektör" if k in ACIKLAMA_SEKTOR
            else "Toplama") for k in OZELLIKLER}


# ─────────────────────────────────────────────────────────────────────────────
# PANELLER ve ÖZELLİKLER (nedensel)
# ─────────────────────────────────────────────────────────────────────────────
def paneller(veri: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {k: pd.DataFrame({s: d[k] for s, d in veri.items()}).sort_index()
            for k in ("open", "high", "low", "close", "volume")}


def ozellikler(veri: dict[str, pd.DataFrame], P: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    C, H, L, V = P["close"], P["high"], P["low"], P["volume"]
    idx = C.index
    r = C.pct_change(fill_method=None)
    m = r.mean(axis=1)                                     # eşit ağırlıklı piyasa getirisi
    f: dict[str, pd.DataFrame] = {}
    f["mom_12_1"] = C.shift(21) / C.shift(252) - 1
    f["mom_6_1"] = C.shift(21) / C.shift(126) - 1
    f["mom_3"] = C / C.shift(63) - 1
    f["donus_5"] = -(C / C.shift(5) - 1)
    f["donus_21"] = -(C / C.shift(21) - 1)
    f["dusuk_vol"] = -r.rolling(63, min_periods=50).std()
    rm = r.rolling(126, min_periods=100)
    mm = m.rolling(126, min_periods=100)
    cov = (r.mul(m, axis=0)).rolling(126, min_periods=100).mean() - rm.mean().mul(mm.mean(), axis=0)
    beta = cov.div(mm.var(ddof=0), axis=0)
    f["dusuk_beta"] = -beta
    resid = r - beta.mul(m, axis=0)
    f["ozgun_vol"] = -resid.rolling(63, min_periods=50).std()
    f["carpiklik"] = r.rolling(63, min_periods=50).skew()
    f["piyango"] = -r.rolling(21, min_periods=15).max()
    f["zirveye_yakin"] = C / H.rolling(252, min_periods=120).max()
    f["dibe_uzak"] = C / L.rolling(252, min_periods=120).min()
    ciro = (C * V).replace(0, np.nan)
    f["illikidite"] = (r.abs() / ciro).rolling(21, min_periods=15).mean()
    f["hacim_soku"] = V.rolling(5).mean() / V.rolling(63, min_periods=40).mean().replace(0, np.nan)
    f["ciro_trend"] = ciro.rolling(21, min_periods=15).mean() / ciro.rolling(126, min_periods=100).mean()
    rng_ = (H - L).replace(0, np.nan)
    f["gun_ici_guc"] = ((C - L) / rng_).rolling(5, min_periods=3).mean()
    f["yukari_gun_orani"] = (r > 0).astype(float).where(r.notna()).rolling(21, min_periods=15).mean()
    tek = {"rsi_14": {}, "cmf_20": {}, "ucuzluk": {}, "trend_200": {}, "atr_yuzde": {}}
    for s, d in veri.items():
        tek["rsi_14"][s] = rsi(d["close"], 14)
        tek["cmf_20"][s] = cmf(d, 20)
        tek["ucuzluk"][s] = tech_cheapness(d)
        tek["trend_200"][s] = d["close"] / d["close"].ewm(span=200, adjust=False, min_periods=200).mean() - 1
        tek["atr_yuzde"][s] = atr(d, BK.atr_len) / d["close"]
    for k, v in tek.items():
        f[k] = pd.DataFrame(v).reindex(index=idx, columns=C.columns)
    f.update(temel_paneller(idx, C.columns, C))           # bilanço (yayın gecikmeli) + sektör
    f.update(PT.toplama_ozellikleri(P))                    # toplama izi (fiyat/hacim/halka açıklık)
    return {k: f[k].replace([np.inf, -np.inf], np.nan) for k in OZELLIKLER}


def hedef(P: dict[str, pd.DataFrame], uygun: pd.DataFrame) -> pd.DataFrame:
    o = P["open"]
    ileri = o.shift(-(UFUK + 1)) / o.shift(-1) - 1
    ileri = ileri.where(uygun)
    return ileri.sub(ileri.mean(axis=1), axis=0)


def uygunluk(veri: dict[str, pd.DataFrame], P: dict[str, pd.DataFrame]) -> pd.DataFrame:
    mask = likidite_maskesi(veri)
    u = pd.DataFrame({s: mask.get(s, pd.Series(dtype=bool)) for s in P["close"].columns})
    u = u.reindex(P["close"].index).fillna(False).astype(bool)
    gecmis = P["close"].notna().cumsum() >= 260
    return u & gecmis


def sira(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    return df.where(mask).rank(axis=1, pct=True)


# ─────────────────────────────────────────────────────────────────────────────
# İSTATİSTİK
# ─────────────────────────────────────────────────────────────────────────────
def ic_serisi(X: pd.DataFrame, Y: pd.DataFrame, mask: pd.DataFrame, tarihler) -> pd.Series:
    m = mask & X.notna() & Y.notna()
    Xr = X.where(m).loc[tarihler].rank(axis=1)
    Yr = Y.where(m).loc[tarihler].rank(axis=1)
    Xd = Xr.sub(Xr.mean(axis=1), axis=0)
    Yd = Yr.sub(Yr.mean(axis=1), axis=0)
    pay = (Xd * Yd).sum(axis=1)
    payda = np.sqrt((Xd ** 2).sum(axis=1) * (Yd ** 2).sum(axis=1))
    n = m.loc[tarihler].sum(axis=1)
    return (pay / payda.replace(0, np.nan)).where(n >= 30).dropna()


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 3 and x.std() > 0 else 0.0


def _p_iki_yonlu(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2))


def benjamini_hochberg(p: dict[str, float], q: float = 0.10) -> set[str]:
    sirali = sorted(p.items(), key=lambda kv: kv[1])
    m, esik_i = len(sirali), -1
    for i, (_, pv) in enumerate(sirali, 1):
        if pv <= q * i / m:
            esik_i = i
    return {k for k, _ in sirali[:esik_i]} if esik_i > 0 else set()


def birlesik_skor(F: dict[str, pd.DataFrame], isaret: dict[str, int], mask: pd.DataFrame) -> pd.DataFrame:
    parcalar = [sira(F[k], mask) * s + (1 - s) / 2 for k, s in isaret.items()]   # s=-1 → 1-sıra
    toplam = sum(p.fillna(0) for p in parcalar)
    sayi = sum(p.notna().astype(int) for p in parcalar)
    return (toplam / sayi.replace(0, np.nan)).where(sayi >= max(1, len(parcalar) // 2))


def buyukluk_grubu(P: dict[str, pd.DataFrame], mask: pd.DataFrame, n_grup: int = 3) -> pd.DataFrame:
    """Her gün likit evreni 63 günlük ortalama TL hacmine göre n_grup'a böler (0 = en küçük)."""
    ciro = (P["close"] * P["volume"]).rolling(63, min_periods=40).mean().where(mask)
    return (ciro.rank(axis=1, pct=True) * n_grup).clip(upper=n_grup - 1e-9).apply(np.floor)


def notr_skor(S: pd.DataFrame, G: pd.DataFrame) -> pd.DataFrame:
    """Büyüklükten arındırılmış skor: her hisse yalnız kendi hacim grubundaki hisselerle yarışır.
    Böylece en iyi %10'luk dilim büyük (BIST30), orta ve küçük hisselerden eşit pay alır."""
    out = pd.DataFrame(np.nan, index=S.index, columns=S.columns)
    for g in range(int(np.nanmax(G.to_numpy())) + 1 if G.notna().any().any() else 0):
        m = G == g
        out = out.fillna(S.where(m).rank(axis=1, pct=True))
    return out.where(S.notna())


def ust_dilim(S: pd.DataFrame, Y: pd.DataFrame, mask: pd.DataFrame, tarihler, oran=0.10, min_n=10) -> pd.Series:
    out = {}
    for t in tarihler:
        s, y = S.loc[t], Y.loc[t]
        ok = mask.loc[t] & s.notna() & y.notna()
        if ok.sum() < 30:
            continue
        k = max(min_n, int(ok.sum() * oran))
        sec = s[ok].nlargest(k).index
        out[t] = y[sec].mean() - MALIYET_GIDIS_DONUS
    return pd.Series(out)


def permutasyon_p(S, Y, mask, tarihler, gercek: float, n=500, oran=0.10, min_n=10, seed=3) -> float:
    rng = np.random.default_rng(seed)
    hazir = []
    for t in tarihler:
        ok = mask.loc[t] & S.loc[t].notna() & Y.loc[t].notna()
        y = Y.loc[t][ok].to_numpy()
        if len(y) < 30:
            continue
        hazir.append((y, max(min_n, int(len(y) * oran))))
    if not hazir:
        return 1.0
    sonuc = np.empty(n)
    for i in range(n):
        sonuc[i] = np.mean([rng.choice(y, k, replace=False).mean() - MALIYET_GIDIS_DONUS for y, k in hazir])
    return float((1 + (sonuc >= gercek).sum()) / (1 + n))


# ─────────────────────────────────────────────────────────────────────────────
# LAB ÇALIŞTIRMA
# ─────────────────────────────────────────────────────────────────────────────
def lab(veri: dict[str, pd.DataFrame]) -> tuple[dict, str]:
    P = paneller(veri)
    U = uygunluk(veri, P)
    F = ozellikler(veri, P)
    Y = hedef(P, U)
    gecerli = Y.notna().sum(axis=1) >= 30
    tum = [t for t in Y.index[gecerli]][260:]                 # ısınma sonrası
    tarihler = tum[::UFUK]                                    # örtüşmeyen 10 günlük adımlar
    kes = int(len(tarihler) * 0.6)
    ogren, sinav = tarihler[:kes], tarihler[kes:]
    tablo, pler = [], {}
    for k in OZELLIKLER:
        ic_o = ic_serisi(F[k], Y, U, ogren)
        ic_s = ic_serisi(F[k], Y, U, sinav)
        t_o = _t(ic_o)
        pler[k] = _p_iki_yonlu(t_o)
        tablo.append({"ozellik": k, "IC_ogren": ic_o.mean(), "t_ogren": t_o,
                      "IC_sinav": ic_s.mean(), "t_sinav": _t(ic_s)})
    tablo = pd.DataFrame(tablo).set_index("ozellik")
    secilen = benjamini_hochberg(pler, 0.10)
    isaret = {k: (1 if tablo.loc[k, "IC_ogren"] > 0 else -1) for k in secilen}
    tablo["secildi"] = tablo.index.map(lambda k: ("+" if isaret[k] > 0 else "−") if k in isaret else "")
    sonuc = {"tarih": datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M"),
             "ogren": [str(ogren[0].date()), str(ogren[-1].date())],
             "sinav": [str(sinav[0].date()), str(sinav[-1].date())],
             "n_hisse": int(U.any().sum()), "isaret": isaret, "durum": "ADAY",
             "ozellik_tablosu": tablo.round(4).reset_index().to_dict("records")}
    if isaret:
        S = birlesik_skor(F, isaret, U)
        ic_s = ic_serisi(S, Y, U, sinav)
        ud = ust_dilim(S, Y, U, sinav)
        p = permutasyon_p(S, Y, U, sinav, ud.mean())
        yillik = ud.groupby(pd.to_datetime(ud.index).year).agg(["size", "mean"])
        sonuc.update({"skor_IC_sinav": float(ic_s.mean()), "skor_t_sinav": _t(ic_s),
                      "ust_dilim_net_fazla": float(ud.mean()), "ust_dilim_t": _t(ud),
                      "ust_dilim_isabet": float((ud > 0).mean()), "perm_p": p,
                      "yillik": {int(y): {"n": int(r["size"]), "ort": float(r["mean"])} for y, r in yillik.iterrows()}})
        if sonuc["skor_t_sinav"] > 2 and ud.mean() > 0 and p < 0.05:
            sonuc["durum"] = "AKTİF"
        # Büyüklük-nötr seçim (liste yalnız BIST30'dan çıkmasın): aynı kriterler, hacim grubu içinde sıra
        G = buyukluk_grubu(P, U)
        Sn = notr_skor(S, G)
        udn = ust_dilim(Sn, Y, U, sinav)
        pn = permutasyon_p(Sn, Y, U, sinav, udn.mean())
        icn = ic_serisi(Sn, Y, U, sinav)
        sonuc["notr"] = {"ust_dilim": float(udn.mean()), "ust_dilim_t": _t(udn), "isabet": float((udn > 0).mean()),
                         "perm_p": pn, "t": _t(icn)}
        sonuc["notr"]["gecti"] = bool(sonuc["notr"]["t"] > 2 and udn.mean() > 0 and pn < 0.05)
        # Tek yöntem: büyüklük-nötr seçim sınavı geçtiyse liste onunla üretilir
        sonuc["secim"] = "notr" if sonuc["notr"]["gecti"] else "ham"
    try:
        sonuc["potansiyel"] = PT.potansiyel_lab(F, P, U, tarihler, ic_serisi, _t, _p_iki_yonlu,
                                                benjamini_hochberg, birlesik_skor, ACIKLAMA)
    except Exception as e:                                # noqa: BLE001
        sonuc["potansiyel"] = {"hata": str(e)[:200]}
    try:
        sonuc["ml"] = ml_sinav(F, Y, U, tarihler, kes)
    except Exception as e:                                # ML çökse de lab sonucu yayınlanır
        sonuc["ml"] = {"hata": str(e)[:200]}
    sonuc["canli"] = defter_degerlendir(P, U)
    return sonuc, rapor_md(sonuc, tablo)


# ─────────────────────────────────────────────────────────────────────────────
# MAKİNE ÖĞRENMESİ RAKİBİ — tüm kriterleri (teknik+temel+sektör) birlikte, ileriye yürüyen
# ─────────────────────────────────────────────────────────────────────────────
ML_GAP = 2            # eğitim ile tahmin arasında boşluk (adım = 10 gün → 20 gün; hedef sızıntısı yok)
ML_YENILE = 6         # her 6 adımda (≈60 iş günü) yeniden eğit


def _ml_tablo(F, Y, U, tarihler):
    satir = []
    for t in tarihler:
        m = U.loc[t] & Y.loc[t].notna()
        if m.sum() < 30:
            continue
        X = pd.DataFrame({k: F[k].loc[t][m].rank(pct=True) for k in OZELLIKLER})
        X["_y"] = Y.loc[t][m].rank(pct=True)
        X["_ham"] = Y.loc[t][m]
        X["_t"] = t
        satir.append(X)
    return pd.concat(satir) if satir else pd.DataFrame()


def ml_sinav(F, Y, U, tarihler, kes) -> dict:
    """Sınav dönemindeki her tarihte yalnız ÖNCEKİ verilerle eğitilmiş gradyan artırma modeli.
    Ölçüt eşitlikçi modelle aynı: IC t, en iyi %10 dilimin maliyet sonrası fazla getirisi, permütasyon."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = _ml_tablo(F, Y, U, tarihler)
    if D.empty:
        return {}
    sira_t = {t: i for i, t in enumerate(tarihler)}
    D["_i"] = D["_t"].map(sira_t)
    sinav = tarihler[kes:]
    tahmin, model, son_egitim = [], None, -10 ** 9
    for t in sinav:
        i = sira_t[t]
        if model is None or i - son_egitim >= ML_YENILE:
            E = D[D["_i"] <= i - ML_GAP]
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            kol = [k for k in OZELLIKLER if E[k].notna().mean() > 0.05]    # verisi olmayan kriter dışarıda
            model.fit(E[kol], E["_y"])
            son_egitim = i
        T = D[D["_t"] == t]
        if len(T):
            tahmin.append(pd.Series(model.predict(T[kol]), index=T.index, name=t))
    S = pd.DataFrame({s.name: s for s in tahmin}).T.reindex(columns=Y.columns)
    S.index = pd.DatetimeIndex(S.index)
    st = [t for t in sinav if t in S.index]
    ic = ic_serisi(S.reindex(Y.index), Y, U, st)
    ud = ust_dilim(S.reindex(Y.index), Y, U, st)
    p = permutasyon_p(S.reindex(Y.index), Y, U, st, ud.mean(), n=300)
    # Son model: hangi kriterler ağır basıyor (permütasyon önemi, son eğitim kümesinde)
    onem = {}
    try:
        from sklearn.inspection import permutation_importance
        E = D[D["_i"] <= sira_t[st[-1]] - ML_GAP]
        E = E.sample(n=min(20000, len(E)), random_state=0)
        r = permutation_importance(model, E[kol], E["_y"], n_repeats=3, random_state=0)
        onem = dict(sorted(zip(kol, r.importances_mean), key=lambda kv: -kv[1])[:8])
    except Exception:
        pass
    sonuc = {"IC": float(ic.mean()), "t": _t(ic), "ust_dilim": float(ud.mean()), "ust_dilim_t": _t(ud),
             "isabet": float((ud > 0).mean()), "perm_p": p, "n_tarih": len(st),
             "onem": {k: float(v) for k, v in onem.items()}}
    sonuc["gecti"] = bool(sonuc["t"] > 2 and sonuc["ust_dilim"] > 0 and p < 0.05)
    return sonuc


def _yuzde(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}".replace(".", ",")


def rapor_md(s: dict, tablo: pd.DataFrame) -> str:
    l = [f"## 🔬 İSTATİSTİK LAB — {s['tarih']}",
         f"Öğrenme {s['ogren'][0]} → {s['ogren'][1]} · Sınav {s['sinav'][0]} → {s['sinav'][1]} · "
         f"{s['n_hisse']} hisse · hedef: 10 iş günü piyasa üstü getiri", ""]
    durum = s["durum"]
    l.append(f"**Model durumu: {'✅ AKTİF' if durum == 'AKTİF' else '🧪 ADAY (izleme)'}**")
    if s["isaret"]:
        l.append("Seçilen kriterler: " + ", ".join(f"{ACIKLAMA[k]} ({'+' if v > 0 else '−'})" for k, v in s["isaret"].items()))
        l.append(f"\nSınav döneminde birleşik skor: IC {s['skor_IC_sinav']:+.3f} (t={s['skor_t_sinav']:+.2f}) · "
                 f"en iyi %10'luk dilim maliyet sonrası 10 günlük fazla getiri {_yuzde(s['ust_dilim_net_fazla'])} "
                 f"(t={s['ust_dilim_t']:+.2f}, isabet %{s['ust_dilim_isabet'] * 100:.0f}) · permütasyon p={s['perm_p']:.3f}")
        if s.get("yillik"):
            l.append("Yıl yıl (en iyi dilim, 10 günlük ort. net fazla getiri): " +
                     " · ".join(f"{y}: {_yuzde(v['ort'])} (n={v['n']})" for y, v in s["yillik"].items()))
    else:
        l.append("Öğrenme döneminde çoklu test düzeltmesinden geçen kriter yok.")
    n_ = s.get("notr") or {}
    if n_:
        l.append(f"\n**⚖️ Büyüklük-nötr seçim (büyük/orta/küçük hisseler eşit pay):** "
                 f"{'✅ GEÇTİ — günlük liste bununla üretilir' if n_['gecti'] else '🧪 geçmedi — liste ham skorla'} · "
                 f"IC t={n_['t']:+.2f} · en iyi %10 dilim {_yuzde(n_['ust_dilim'])} / 10 gün "
                 f"(t={n_['ust_dilim_t']:+.2f}, isabet %{n_['isabet'] * 100:.0f}) · permütasyon p={n_['perm_p']:.3f}")
    pt = s.get("potansiyel") or {}
    l.append(PT.potansiyel_md(pt, ACIKLAMA) if not pt.get("hata") else f"\n_Potansiyel hedefi çalışmadı: {pt['hata']}_")
    ml = s.get("ml") or {}
    if ml.get("n_tarih"):
        l.append(f"\n**🤖 Makine öğrenmesi rakibi (tüm {len(OZELLIKLER)} kriter, ileriye yürüyen):** "
                 f"{'✅ GEÇTİ' if ml['gecti'] else '🧪 geçmedi'} · IC t={ml['t']:+.2f} · en iyi %10 dilim "
                 f"{_yuzde(ml['ust_dilim'])} / 10 gün (t={ml['ust_dilim_t']:+.2f}, isabet %{ml['isabet'] * 100:.0f}) · "
                 f"permütasyon p={ml['perm_p']:.3f}")
        if ml.get("onem"):
            l.append("En etkili kriterler: " + ", ".join(ACIKLAMA[k] for k in ml["onem"]))
    elif ml.get("hata"):
        l.append(f"\n_ML rakibi çalışmadı: {ml['hata']}_")
    l.append("\n| Grup | Kriter | IC öğrenme | t | IC sınav | t | Seçildi |\n|---|---|---|---|---|---|---|")
    for k, r in tablo.sort_values("t_ogren", key=np.abs, ascending=False).iterrows():
        l.append(f"| {GRUP[k]} | {ACIKLAMA[k]} | {r['IC_ogren']:+.3f} | {r['t_ogren']:+.2f} | {r['IC_sinav']:+.3f} | "
                 f"{r['t_sinav']:+.2f} | {r['secildi']} |")
    c = s.get("canli") or {}
    l.append(f"\n**Canlı (yayınlanmış seçimler, gerçekleşen):** "
             + (f"{c['n']} seçim · ort. 10 günlük fazla getiri {_yuzde(c['ort'])} · isabet %{c['isabet'] * 100:.0f}"
                if c.get("n") else "henüz olgunlaşmış seçim yok (her seçim 10 iş günü sonra ölçülür)"))
    l.append("\n_IC: kriter sırası ile sonraki 10 günlük piyasa-üstü getiri sırası arasındaki korelasyon. "
             "|t|>2 anlamlı kabul edilir. Seçim yalnız öğrenme döneminde yapılır; sınav dönemi modelin görmediği veridir._")
    return "\n".join(l)


# ─────────────────────────────────────────────────────────────────────────────
# CANLI SKOR + YAYIN DEFTERİ
# ─────────────────────────────────────────────────────────────────────────────
def model_oku(yol: str | None = None) -> dict | None:
    yol = yol or MODEL
    if not os.path.exists(yol):
        return None
    with open(yol, encoding="utf-8") as fh:
        return json.load(fh)


_ONBELLEK: dict = {}


def _hazirla(veri):
    """Aynı veri için paneller/özellikler bir kez hesaplanır (günlük raporda birden çok skor çağrısı)."""
    k = id(veri)
    if _ONBELLEK.get("k") != k:
        P = paneller(veri)
        U = uygunluk(veri, P)
        _ONBELLEK.update(k=k, v=(P, U, ozellikler(veri, P)))
    return _ONBELLEK["v"]


def gunun_skorlari(veri: dict[str, pd.DataFrame], model: dict, secim: str | None = None) -> pd.Series:
    P, U, F = _hazirla(veri)
    S = birlesik_skor(F, {k: int(v) for k, v in model["isaret"].items()}, U)
    if (secim or model.get("secim")) == "notr":
        S = notr_skor(S, buyukluk_grubu(P, U))
    son = S.index[-1]
    return S.loc[son].dropna().sort_values(ascending=False)


def gunun_potansiyel(veri: dict[str, pd.DataFrame], model: dict) -> pd.Series:
    pt = model.get("potansiyel") or {}
    if not pt.get("isaret"):
        return pd.Series(dtype=float)
    P, U, F = _hazirla(veri)
    S = birlesik_skor(F, {k: int(v) for k, v in pt["isaret"].items()}, U)
    return S.iloc[-1].dropna().sort_values(ascending=False)


def defter_yaz(tarih, satirlar: list[dict], yol: str | None = None) -> None:
    yol = yol or DEFTER
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    yeni = pd.DataFrame(satirlar)
    if os.path.exists(yol):
        eski = pd.read_csv(yol)
        eski = eski[eski["tarih"] != str(tarih)]
        yeni = pd.concat([eski, yeni], ignore_index=True)
    yeni.to_csv(yol, index=False)


def defter_degerlendir(P: dict[str, pd.DataFrame], U: pd.DataFrame, yol: str | None = None) -> dict:
    yol = yol or DEFTER
    if not os.path.exists(yol):
        return {}
    d = pd.read_csv(yol)
    if d.empty:
        return {}
    Y = hedef(P, U)
    gercek = []
    for _, r in d.iterrows():
        t = pd.Timestamp(r["tarih"])
        if t in Y.index and r["hisse"] in Y.columns and np.isfinite(Y.loc[t, r["hisse"]]):
            gercek.append(Y.loc[t, r["hisse"]] - MALIYET_GIDIS_DONUS)
    if not gercek:
        return {}
    g = np.array(gercek)
    return {"n": int(len(g)), "ort": float(g.mean()), "isabet": float((g > 0).mean())}


# ─────────────────────────────────────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────────────────────────────────────
def _sentetik(n_hisse=60, n=900, seed=0, sinyal=0.0):
    """sinyal>0: 'donus_5' gerçekten işe yarasın (kısa vadeli geri dönüş enjekte edilir)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
    veri = {}
    for i in range(n_hisse):
        e = rng.normal(0, 0.02, n)
        r = e.copy()
        for t in range(5, n):
            r[t] -= sinyal * e[t - 5:t].sum() / 5      # geçmiş 5 günün tersine eğilim
        c = 50 * np.exp(np.cumsum(r))
        o = np.concatenate([[c[0]], c[:-1]])
        h = np.maximum(o, c) * 1.005
        lo = np.minimum(o, c) * 0.995
        veri[f"T{i:02d}"] = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                                          "volume": rng.integers(2e6, 6e6, n).astype(float)}, index=idx)
    return veri


def selftest() -> None:
    print("LAB SELF-TEST\n" + "=" * 60)
    BK.min_likit_mtl = 0.0
    # 1) Rastgele veride model AKTİF olmamalı
    s0, _ = lab(_sentetik(seed=1))
    print(f"[1] Rastgele veri: seçilen {list(s0['isaret'])} · durum {s0['durum']}")
    assert s0["durum"] != "AKTİF", "rastgele veride model aktif oldu (aşırı uyum)"
    # 2) Gerçek sinyal enjekte edilince bulunmalı
    s1, md = lab(_sentetik(seed=2, sinyal=0.6))
    print(f"[2] Sinyalli veri: seçilen {s1['isaret']} · durum {s1['durum']} · "
          f"sınav t={s1.get('skor_t_sinav', 0):+.2f} p={s1.get('perm_p', 1):.3f}")
    assert "donus_5" in s1["isaret"] and s1["isaret"]["donus_5"] > 0, "enjekte sinyal bulunamadı"
    assert s1["durum"] == "AKTİF", "gerçek sinyal terfi etmedi"
    # 3) İleri-bakış: gelecekteki fiyatları bozmak geçmiş özellikleri değiştirmemeli
    v = _sentetik(seed=3)
    P = paneller(v)
    F1 = ozellikler(v, P)
    v2 = {k: d.copy() for k, d in v.items()}
    for d in v2.values():
        d.iloc[-100:] *= 1.8
    F2 = ozellikler(v2, paneller(v2))
    kes = P["close"].index[-120]
    for k in OZELLIKLER:
        a, b = F1[k].loc[:kes], F2[k].loc[:kes]
        assert np.allclose(a.fillna(0), b.fillna(0)), f"{k}: İLERİ-BAKIŞ"
    print(f"[3] İleri-bakış yok — {len(OZELLIKLER)} özelliğin hiçbiri gelecekten etkilenmiyor")
    print("\n" + md[:900])
    print("\nTÜM TESTLER GEÇTİ ✓")


def main() -> None:
    ap = argparse.ArgumentParser(description="BIST istatistik laboratuvarı")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calistir", action="store_true")
    ap.add_argument("--bar", type=int, default=1500)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.calistir:
        BK.n_bars = a.bar
        print("Veri indiriliyor (tüm BIST)...")
        veri = veri_getir(likit_filtre=False)
        sonuc, md = lab(veri)
        os.makedirs(LAB, exist_ok=True)
        hedef_yol = MODEL
        dz = dondurma()
        if dz:                       # deneme dönemi: günlük liste sabit modelle; yeni model gölgede bekler
            hedef_yol = MODEL_ADAY
            sonuc["golge"] = True
            md = (f"> ❄️ **Deneme dönemi ({dz['bas']} → {dz['bitis']}):** günlük listeler {dz['model_tarih']} tarihli "
                  f"SABİT modelle üretiliyor. Bu yeni sonuç gölge model olarak kaydedildi ve ayrı varyant olarak ölçülüyor.\n\n" + md)
        with open(hedef_yol, "w", encoding="utf-8") as fh:
            json.dump(sonuc, fh, ensure_ascii=False, indent=1, default=str)
        with open(RAPOR, "w", encoding="utf-8") as fh:
            fh.write(md)
        # Model gelişim günlüğü (karne bunu haftadan haftaya gösterir)
        satir = pd.DataFrame([{"tarih": sonuc["tarih"][:10], "durum": sonuc["durum"], "n_kriter": len(sonuc["isaret"]),
                               "skor_t_sinav": sonuc.get("skor_t_sinav", np.nan),
                               "ust_dilim_net": sonuc.get("ust_dilim_net_fazla", np.nan),
                               "perm_p": sonuc.get("perm_p", np.nan),
                               "canli_ort": (sonuc.get("canli") or {}).get("ort", np.nan),
                               "ml_ust_dilim": (sonuc.get("ml") or {}).get("ust_dilim", np.nan),
                               "notr_ust_dilim": (sonuc.get("notr") or {}).get("ust_dilim", np.nan),
                               "secim": sonuc.get("secim", "ham"),
                               "pot_durum": (sonuc.get("potansiyel") or {}).get("durum", ""),
                               "pot_kat": (sonuc.get("potansiyel") or {}).get("kat", np.nan),
                               "ml_t": (sonuc.get("ml") or {}).get("t", np.nan),
                               "kriterler": " ".join(f"{k}{'+' if v > 0 else '-'}" for k, v in sonuc["isaret"].items())}])
        yol = f"{LAB}/lab_gecmisi.csv"
        if os.path.exists(yol):
            eski = pd.read_csv(yol)
            satir = pd.concat([eski[eski["tarih"] != satir["tarih"].iloc[0]], satir], ignore_index=True)
        satir.to_csv(yol, index=False)
        print(md)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
