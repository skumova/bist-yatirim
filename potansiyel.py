"""
YÜKSEK POTANSİYEL (PATLAMA) KATMANI — aynı öğrenen laboratuvarın ikinci hedefi
==============================================================================

Soru: "Hangi hisse önümüzdeki 20 iş gününde, önce %10 düşmeden %20 yükselir — ve ne zaman alınmalı?"

* Hedef (patlama)   : ertesi açılıştan giriş; 20 iş günü içinde önce +%20'ye ulaşırsa 1, önce −%10
                      (aynı gün ikisi birden → stop sayılır) ya da hiçbiri olmazsa 0.
* Zamanlama testi   : (A) hemen al  ·  (B) KIRILIMDA al: sonraki 10 gün içinde kapanış 20 günlük zirveyi
                      1,5× ortalama hacimle aşarsa ertesi açılışta gir. Hangisi sınavda daha iyiyse o yazılır.
* Kriterler         : laboratuvarın tüm teknik + bilanço + sektör kriterleri + TOPLAMA İZİ kriterleri
                      (aşağıda). Kurum bazlı takas verisi ücretsiz kaynakta yok; toplama fiyat/hacimden ölçülür.
* Öğren / sına      : ilk %60 öğrenme, son %40 sınav (görülmemiş). Benjamini-Hochberg ile kriter seçimi,
                      eşit ağırlıklı skor. Terfi: sınavda en iyi %10'un patlama oranı evrenin ≥1,5 katı,
                      permütasyon p<0,05 ve 20 günlük ortalama net fazla getiri > 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UFUK_P = 20
HEDEF_Y = 0.20
STOP_Y = 0.10
TETIK_GUN = 10
MALIYET = 0.0026

ACIKLAMA_TOPLAMA = {
    "obv_ayrisma": "OBV yükselirken fiyat yatay (sessiz toplama, 20 gün)",
    "sikisma": "fiyat sıkışması (20g aralık / 120g aralık)",
    "hacim_kurumasi_donus": "hacim kuruduktan sonra artış (5g/20g ÷ 20g/120g)",
    "yukari_hacim_payi": "yükselen günlerin hacim payı (20 gün)",
    "dip_toplama": "dipten uzaklaşmadan hacim artışı (dibe yakınlık × hacim)",
    "halka_aciklik": "halka açık piyasa değeri oranı (düşük = sığ, bebek)",
    "kucukluk": "küçük piyasa değeri (log)",
    "zirve_kirilim_yakin": "20 günlük zirveye yakınlık",
}


def toplama_ozellikleri(P: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    import os
    C, H, L, V = P["close"], P["high"], P["low"], P["volume"]
    r = C.pct_change(fill_method=None)
    f = {}
    obv = (np.sign(r).fillna(0) * V).cumsum()
    obv_d = (obv - obv.shift(20)) / V.rolling(20, min_periods=15).sum().replace(0, np.nan)
    fiyat_d = (C / C.shift(20) - 1).abs()
    f["obv_ayrisma"] = obv_d - fiyat_d * 3
    rng20 = H.rolling(20, min_periods=15).max() / L.rolling(20, min_periods=15).min() - 1
    rng120 = H.rolling(120, min_periods=90).max() / L.rolling(120, min_periods=90).min() - 1
    f["sikisma"] = -(rng20 / rng120.replace(0, np.nan))
    v5, v20, v120 = (V.rolling(n, min_periods=max(3, n * 3 // 4)).mean() for n in (5, 20, 120))
    f["hacim_kurumasi_donus"] = (v5 / v20) / (v20 / v120).replace(0, np.nan)
    yukari = V.where(r > 0, 0.0)
    f["yukari_hacim_payi"] = yukari.rolling(20, min_periods=15).sum() / V.rolling(20, min_periods=15).sum().replace(0, np.nan)
    dibe = L.rolling(120, min_periods=90).min() / C
    f["dip_toplama"] = dibe * (v20 / v120)
    f["zirve_kirilim_yakin"] = C / H.rolling(20, min_periods=15).max()
    hao, pdg = {}, {}
    for s in C.columns:
        yol = f"data/temel/gunluk/{s}.csv.gz"
        if os.path.exists(yol):
            g = pd.read_csv(yol, usecols=["tarih", "PD", "HAO_PD"], parse_dates=["tarih"]).drop_duplicates("tarih")
            g = g.set_index("tarih")
            gun = pd.DatetimeIndex(C.index).normalize()
            g = g.reindex(gun.union(g.index)).ffill(limit=5).reindex(gun)
            hao[s] = (g["HAO_PD"] / g["PD"]).values
            pdg[s] = np.log(g["PD"].where(g["PD"] > 0)).values
    f["halka_aciklik"] = pd.DataFrame(hao, index=C.index).reindex(columns=C.columns)
    f["kucukluk"] = -pd.DataFrame(pdg, index=C.index).reindex(columns=C.columns)
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def _sonuc(O, H, L, C, i0, n):
    """i0 giriş satırı (açılışta), n hisse vektörü. Dönüş: patlama (0/1), 20g getiri."""
    e = O[i0]
    son = min(i0 + UFUK_P, len(O))
    pat = np.zeros(n)
    bitti = np.zeros(n, bool)
    for j in range(i0, son):
        stop = (L[j] <= e * (1 - STOP_Y)) & ~bitti
        bitti |= stop
        hit = (H[j] >= e * (1 + HEDEF_Y)) & ~bitti
        pat[hit] = 1
        bitti |= hit
    ret = C[son - 1] / e - 1 if son - i0 == UFUK_P else np.full(n, np.nan)
    pat = np.where(np.isfinite(e) & (son - i0 == UFUK_P), pat, np.nan)
    return pat, ret


def hedefler(P, tarihler):
    """Her örnek tarih için (A) hemen ve (B) kırılımda giriş sonuçları."""
    O, H, L, C, V = (P[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    idx = {t: i for i, t in enumerate(P["close"].index)}
    n = C.shape[1]
    zirve20 = P["high"].rolling(20, min_periods=15).max().to_numpy(float)
    hac20 = P["volume"].rolling(20, min_periods=15).mean().to_numpy(float)
    A_p, A_r, B_p, B_r = {}, {}, {}, {}
    for t in tarihler:
        i = idx[t]
        if i + 1 + UFUK_P > len(O):
            continue
        A_p[t], A_r[t] = _sonuc(O, H, L, C, i + 1, n)
        bp, br = np.full(n, np.nan), np.full(n, np.nan)
        tet = np.zeros(n, bool)
        for d in range(i + 1, min(i + 1 + TETIK_GUN, len(O) - 1 - UFUK_P)):
            yeni = (~tet) & (C[d] > zirve20[i]) & (V[d] > 1.5 * hac20[i])
            if yeni.any():
                p_, r_ = _sonuc(O, H, L, C, d + 1, n)
                bp[yeni], br[yeni] = p_[yeni], r_[yeni]
                tet |= yeni
        B_p[t], B_r[t] = bp, br
    kol = P["close"].columns
    df = lambda d: pd.DataFrame(d, index=kol).T  # noqa: E731
    return df(A_p), df(A_r), df(B_p), df(B_r)


def potansiyel_lab(F, P, U, tarihler_10, ic_serisi, _t, _p, bh, birlesik_skor, aciklama) -> dict:
    tum = list(tarihler_10)[::2]                               # 20 günlük örtüşmeyen adımlar
    Ap, Ar, Bp, Br = hedefler(P, tum)
    tum = [t for t in tum if t in Ap.index]
    kes = int(len(tum) * 0.6)
    ogren, sinav = tum[:kes], tum[kes:]
    Y = Ap.reindex(P["close"].index)
    pler, ic_o = {}, {}
    for k, X in F.items():
        s = ic_serisi(X, Y, U, ogren)
        ic_o[k] = s.mean()
        pler[k] = _p(_t(s))
    sec = bh(pler, 0.10)
    isaret = {k: (1 if ic_o[k] > 0 else -1) for k in sec}
    out = {"isaret": isaret, "durum": "ADAY", "ogren": [str(ogren[0].date()), str(ogren[-1].date())],
           "sinav": [str(sinav[0].date()), str(sinav[-1].date())]}
    if not isaret:
        return out
    S = birlesik_skor(F, isaret, U)
    rng = np.random.default_rng(7)
    sat = {"A": [], "B": []}
    taban, perm_pool = [], []
    for t in sinav:
        ok = U.loc[t] & S.loc[t].notna() & Ap.loc[t].notna()
        if ok.sum() < 30:
            continue
        k = max(10, int(ok.sum() * 0.10))
        top = S.loc[t][ok].nlargest(k).index
        evren_r = Ar.loc[t][ok].mean()
        taban.append(Ap.loc[t][ok].mean())
        sat["A"].append((Ap.loc[t][top].mean(), Ar.loc[t][top].mean() - evren_r - MALIYET, k))
        b = Bp.loc[t][top].dropna()
        if len(b):
            sat["B"].append((b.mean(), Br.loc[t][b.index].mean() - evren_r - MALIYET, len(b) / k))
        perm_pool.append((Ap.loc[t][ok].to_numpy(), k))
    if not sat["A"]:
        return out
    tb = float(np.mean(taban))
    a = np.array(sat["A"])
    gercek = a[:, 0].mean()
    sim = [np.mean([rng.choice(y, k, replace=False).mean() for y, k in perm_pool]) for _ in range(500)]
    p = float((1 + np.sum(np.array(sim) >= gercek)) / 501)
    sonuc_a = {"patlama": float(gercek), "fazla20": float(a[:, 1].mean()), "t_fazla": _t(pd.Series(a[:, 1]))}
    out.update({"taban": tb, "A": sonuc_a, "perm_p": p, "kat": float(gercek / tb) if tb > 0 else np.nan,
                "n_tarih": len(a)})
    if sat["B"]:
        b = np.array(sat["B"])
        out["B"] = {"patlama": float(np.nanmean(b[:, 0])), "fazla20": float(np.nanmean(b[:, 1])),
                    "tetik_orani": float(b[:, 2].mean())}
    iyi_b = "B" in out and out["B"]["patlama"] > gercek and out["B"]["fazla20"] > sonuc_a["fazla20"]
    out["zamanlama"] = "kirilim" if iyi_b else "hemen"
    z = out["B"] if iyi_b else sonuc_a
    if out["kat"] >= 1.5 and p < 0.05 and z["fazla20"] > 0:
        out["durum"] = "AKTİF"
    return out


def potansiyel_md(s: dict, aciklama: dict) -> str:
    if not s or not s.get("isaret"):
        return "\n**🚀 Yüksek potansiyel (patlama) hedefi:** öğrenmede anlamlı kriter çıkmadı."
    l = [f"\n**🚀 Yüksek potansiyel (20 günde önce +%20, −%10'dan önce):** "
         f"{'✅ AKTİF' if s['durum'] == 'AKTİF' else '🧪 ADAY (izleme)'}"]
    if s.get("A"):
        l.append(f"Sınavda en iyi %10: patlama oranı %{s['A']['patlama'] * 100:.1f} (evren %{s['taban'] * 100:.1f}, "
                 f"{s['kat']:.1f} kat) · 20 günlük net fazla getiri {s['A']['fazla20'] * 100:+.2f}% · permütasyon p={s['perm_p']:.3f}")
        if s.get("B"):
            l.append(f"Kırılımda alım: patlama %{s['B']['patlama'] * 100:.1f} · fazla getiri {s['B']['fazla20'] * 100:+.2f}% · "
                     f"adayların %{s['B']['tetik_orani'] * 100:.0f}'i tetiklendi → seçilen zamanlama: "
                     f"**{'kırılımda al' if s['zamanlama'] == 'kirilim' else 'hemen al'}**")
    l.append("Kriterler: " + ", ".join(f"{aciklama.get(k, k)} ({'+' if v > 0 else '−'})" for k, v in s["isaret"].items()))
    return "\n".join(l)
