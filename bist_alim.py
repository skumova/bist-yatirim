"""
BIST ALIM MOTORU — yapı · likidite · FVG · Fibonacci · GARCH + Monte Carlo · permütasyon testi
=============================================================================================

Çıktı: yalnızca ALINACAK hisseler. Her biri için net giriş, yapısal stop, likidite/Fibonacci
hedefleri ve GARCH(1,1)-t + filtrelenmiş tarihsel simülasyon (FHS) Monte Carlo'dan
"hedef stoptan önce gelir mi" olasılıkları.

SETUP'LAR (kurallar ÖNCEDEN sabitlendi; sonuca bakıp ayarlanmadı)
-----------------------------------------------------------------
Yapı (nedensel): swing tepe/dip = ±3 barın en yüksek/en düşüğü; ancak 3 bar SONRA
onaylanmış sayılır (ICT/SMC backtest'lerinde en sık ileri-bakış hatası budur).

SUPURME  Likidite süpürme + geri alım (sell-side liquidity sweep & reclaim)
         Bugünün dibi son onaylı swing dibin ALTINA iniyor (stoplar avlanıyor) ama
         kapanış o seviyenin ÜSTÜNDE ve mum yeşil; hisse EMA200 üstünde (trend).
         Stop  : süpürme dibi − 0,1·ATR
         H1    : son onaylı swing tepe (üstteki alış-tarafı likidite)
         H2    : süpürme dibi→swing tepe dalgasının 1,272 Fibonacci uzatması
OTE_FVG  Yapı kırılımı (BOS) sonrası Fibonacci OTE + FVG geri çekilmesi
         Kapanış son onaylı swing tepeyi kırar (BOS). 20 bar içinde fiyat dalganın
         0,5–0,786 geri çekilme bölgesine iner, bu bölgeyle kesişen DOLMAMIŞ bir boğa
         FVG'sine (low[j] > high[j−2] boşluğu) dokunur ve yeşil kapanır.
         Stop  : min(bugünün dibi, 0,886 geri çekilme) − 0,1·ATR
         H1    : dalga tepesi (eşit tepe likiditesi)
         H2    : dalganın 1,272 Fibonacci uzatması
BANKER   Mevcut BANKER çekirdeği (dövülmüş + CMF>0). Stop 1·ATR, H1 1,5R, H2 3R.

Ortak: H1'e mesafe en az 1R değilse işlem yok. Giriş ERTESİ AÇILIŞ; açılış stopun
altında ya da H1'in üstündeyse veya tavandansa işlem yok. H1'de yarısı satılır ve stop
girişe çekilir; H2'de kalanı; 15 işlem günü zaman-stopu (BANKER 10). Gap'te çıkış açılıştan.

DOĞRULAMA
---------
* Permütasyon testi (giriş zamanlaması): her gerçek işlem, AYNI hissede, AYNI stop/hedef
  geometrisiyle (stop = m·ATR, H1/H2 = aynı R katları) RASTGELE bir uygun günde tekrar
  oynanır; 300 permütasyon → ortalama R dağılımı → p-değeri. Setup'ın değeri gerçekten
  "o günü seçmesinden" geliyorsa p küçük çıkar.
* Ölçüt (önceden): p < 0,05 VE iki alt dönemde de ortalama R permütasyon ortalamasının üstünde.
* Kalibrasyon: geçmiş işlemlerde Monte Carlo'nun "H1 stoptan önce" olasılığı ile gerçekleşen
  oran karşılaştırılır (Brier skoru, taban orana karşı). Olasılıklar ancak kalibre ise anlamlıdır.

Kullanım:
  python bist_alim.py --selftest
  python bist_alim.py --backtest --bar 1500        # gerçek veri: setup'lar + permütasyon + kalibrasyon
  python bist_alim.py --canli --rapor rapor.md     # bugünün ALIM listesi
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from bist_veri import CFG as BK, atr, cmf, likidite_maskesi, tech_cheapness, veri_getir

warnings.filterwarnings("ignore")


@dataclass
class Cfg:
    k_swing: int = 3
    bos_pencere: int = 20
    sure: int = 15
    sure_banker: int = 10
    min_r_h1: float = 1.0
    maliyet: float = 0.0013
    isinma: int = 252
    n_perm: int = 300
    mc_yol: int = 5000
    mc_gun: int = 15
    garch_pencere: int = 750
    kalibrasyon_ornek: int = 250
    sermaye: float = 100_000.0
    risk_pct: float = 0.01
    maks_poz_pct: float = 0.25
    maks_liste: int = 10


CFG = Cfg()

# Gerçek veri doğrulamasının son sonucu (bist_alim.py --backtest ile güncellenir; elle işlenir).
# None = henüz doğrulanmadı.
DOGRULAMA: dict[str, dict | None] = {
    # 11.12.2026 · 604 hisse · 1500 bar · 300 permütasyon (Actions run 48782730613)
    "SUPURME": {"gecti": False, "p": 0.82, "n": 2245, "ort_R": 0.078, "perm_R": 0.116, "mc_beceri": 0.14},
    "OTE_FVG": {"gecti": False, "p": 1.0, "n": 1465, "ort_R": -0.021, "perm_R": 0.070, "mc_beceri": 0.08},
    "BANKER": {"gecti": False, "p": 0.69, "n": 191, "ort_R": 0.000, "perm_R": 0.052, "mc_beceri": 0.02},
}
# Okuma: hiçbir setup'ın GİRİŞ ZAMANLAMASI rastgele güne karşı üstün değil. Aynı stop/hedef
# geometrisi rastgele günlerde bile hafif pozitif (nominal TL yükselişi). GARCH-MC olasılıkları
# ise kalibre (SUPURME/OTE_FVG'de taban orandan iyi) → liste MC beklenen R'ye göre sıralanır.


# ─────────────────────────────────────────────────────────────────────────────
# YAPI  (nedensel)
# ─────────────────────────────────────────────────────────────────────────────
def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def yapi(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Her t kapanışında BİLİNEN yapı: son onaylı swing tepe/dip, FVG listesi vb."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, k = len(c), CFG.k_swing
    sh = np.full(n, np.nan); shi = np.full(n, -1)
    sl = np.full(n, np.nan); sli = np.full(n, -1)
    sl_once_sh = np.full(n, np.nan)          # son swing tepeden ÖNCEKİ son swing dip (dalga tabanı)
    son_sh, son_shi, son_sl, son_sli = np.nan, -1, np.nan, -1
    dipler: list[tuple[int, float]] = []
    for t in range(n):
        i = t - k
        if i >= k:
            if h[i] >= h[i - k:i + k + 1].max():
                son_sh, son_shi = h[i], i
            if l[i] <= l[i - k:i + k + 1].min():
                son_sl, son_sli = l[i], i
                dipler.append((i, l[i]))
        sh[t], shi[t], sl[t], sli[t] = son_sh, son_shi, son_sl, son_sli
        if son_shi >= 0:
            onceki = [p for (j, p) in dipler if j < son_shi]
            sl_once_sh[t] = onceki[-1] if onceki else np.nan
    return {"o": o, "h": h, "l": l, "c": c, "sh": sh, "shi": shi, "sl": sl, "sli": sli,
            "sl_once_sh": sl_once_sh, "atr": atr(df, BK.atr_len).to_numpy(),
            "ema200": _ema(c, 200)}


def fvg_listesi(h: np.ndarray, l: np.ndarray, bas: int, bit: int) -> list[tuple[float, float, int]]:
    """[bas, bit] arasında oluşan ve bit'e kadar DOLMAMIŞ boğa FVG'leri: (alt, üst, j)."""
    out = []
    for j in range(max(bas, 2), bit + 1):
        if l[j] > h[j - 2]:
            alt, ust = h[j - 2], l[j]
            if j + 1 <= bit and l[j + 1:bit + 1].min(initial=np.inf) <= alt:
                continue                      # tamamen doldu
            out.append((alt, ust, j))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# SETUP'LAR  → her biri {t: (stop, h1, h2, bilgi)}
# ─────────────────────────────────────────────────────────────────────────────
def setup_supurme(y: dict) -> dict[int, tuple]:
    o, h, l, c, a = y["o"], y["h"], y["l"], y["c"], y["atr"]
    out = {}
    for t in range(1, len(c)):
        sl = y["sl"][t - 1]                   # dünkü bilgiyle bilinen swing dip
        if not (np.isfinite(sl) and np.isfinite(a[t]) and np.isfinite(y["ema200"][t])):
            continue
        if l[t] < sl and c[t] > sl and c[t] > o[t] and c[t] > y["ema200"][t]:
            H = y["sh"][t]
            stop = l[t] - 0.1 * a[t]
            R = c[t] - stop
            if not (np.isfinite(H) and R > 0 and H - c[t] >= CFG.min_r_h1 * R):
                continue
            h2 = max(H + 0.272 * (H - l[t]), H + 0.5 * R)
            out[t] = (stop, H, h2, {"supurulen": sl, "likidite_tepe": H})
    return out


def setup_ote_fvg(y: dict) -> dict[int, tuple]:
    o, h, l, c, a = y["o"], y["h"], y["l"], y["c"], y["atr"]
    out = {}
    aktif = None                              # (bos_t, L, L_i)
    for t in range(1, len(c)):
        sh_dun = y["sh"][t - 1]
        if np.isfinite(sh_dun) and c[t] > sh_dun and c[t - 1] <= sh_dun:
            L = y["sl"][t]
            Li = int(y["sli"][t])
            aktif = (t, L, Li) if np.isfinite(L) and Li >= 0 else None
            continue
        if aktif is None:
            continue
        bos_t, L, Li = aktif
        if t - bos_t > CFG.bos_pencere or l[t] < L:
            aktif = None
            continue
        H = h[bos_t:t].max()
        D = H - L
        if D <= 0 or not np.isfinite(a[t]):
            continue
        z_ust, z_alt = H - 0.5 * D, H - 0.786 * D
        if not (l[t] <= z_ust and c[t] >= z_alt and c[t] > o[t]):
            continue
        fvg = [f for f in fvg_listesi(h, l, Li, t - 1) if f[1] >= z_alt and f[0] <= z_ust and l[t] <= f[1]]
        if not fvg:
            continue
        stop = min(l[t], H - 0.886 * D) - 0.1 * a[t]
        R = c[t] - stop
        if R <= 0 or H - c[t] < CFG.min_r_h1 * R:
            continue
        out[t] = (stop, H, H + 0.272 * D,
                  {"dalga_dip": L, "dalga_tepe": H, "fib_0.5": z_ust, "fib_0.618": H - 0.618 * D,
                   "fib_0.786": z_alt, "fvg": (round(fvg[-1][0], 2), round(fvg[-1][1], 2))})
        aktif = None                          # dalga başına tek giriş
    return out


def setup_banker(df: pd.DataFrame, y: dict) -> dict[int, tuple]:
    kos = ((tech_cheapness(df) >= BK.gate) & (cmf(df, 20) > 0.02)
           & (df["close"].pct_change(20) < -0.02)).to_numpy()
    kenar = kos & ~np.concatenate([[False], kos[:-1]])
    out = {}
    for t in np.flatnonzero(kenar):
        a, c = y["atr"][t], y["c"][t]
        if np.isfinite(a) and a > 0:
            out[t] = (c - a, c + 1.5 * a, c + 3 * a, {})
    return out


SETUPLAR = ("SUPURME", "OTE_FVG", "BANKER")


def setuplar(df: pd.DataFrame) -> tuple[dict, dict]:
    y = yapi(df)
    return y, {"SUPURME": setup_supurme(y), "OTE_FVG": setup_ote_fvg(y), "BANKER": setup_banker(df, y)}


# ─────────────────────────────────────────────────────────────────────────────
# İŞLEM SİMÜLATÖRÜ  (gap gerçekçi; H1'de yarı + başabaş; H2; zaman stopu)
# ─────────────────────────────────────────────────────────────────────────────
def islem(y: dict, i: int, stop: float, h1: float, h2: float, sure: int):
    """Döner (R, h1_once_mi) veya None (giriş geçersiz)."""
    o, h, l, c = y["o"], y["h"], y["l"], y["c"]
    n = len(c)
    if i + 1 >= n:
        return None
    g = o[i + 1]
    if not np.isfinite(g) or g <= stop or g >= h1 or g >= c[i] * 1.095:
        return None
    # R = PLANLANAN risk (sinyal kapanışı − stop). Gerçek girişe göre ölçmek, açılış stopa
    # yakın geldiğinde paydayı küçültüp maliyeti/küçük hareketleri onlarca R'ye şişirir.
    R = c[i] - stop
    if R <= 0:
        return None
    mR = g * CFG.maliyet * 2 / R
    yari, r1, sc = False, 0.0, stop
    for j in range(i + 1, min(i + 1 + sure, n)):
        if l[j] <= sc:
            rr = (min(o[j], sc) - g) / R
            return ((0.5 * r1 + 0.5 * rr) if yari else rr) - mR, yari
        if h[j] >= h2:
            r2 = (h2 - g) / R
            return ((0.5 * r1 + 0.5 * r2) if yari else r2) - mR, True
        if not yari and h[j] >= h1:
            yari, r1, sc = True, (h1 - g) / R, g
    rr = (c[min(i + sure, n - 1)] - g) / R
    return ((0.5 * r1 + 0.5 * rr) if yari else rr) - mR, yari


# ─────────────────────────────────────────────────────────────────────────────
# GARCH(1,1)-t + FHS MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────
def monte_carlo(kapanis: np.ndarray, giris: float, stop: float, h1: float, h2: float,
                gun: int | None = None, yol: int | None = None, seed: int = 0) -> dict:
    """Kapanış yolları: GARCH(1,1) (Student-t) ile koşullu oynaklık, standartlaştırılmış
    artıkların bootstrap'ı (FHS). Olasılıklar KAPANIŞ bazlıdır (gün içi dokunuşu saymaz)."""
    from arch import arch_model  # noqa: PLC0415
    gun = gun or CFG.mc_gun
    yol = yol or CFG.mc_yol
    x = kapanis[np.isfinite(kapanis)][-CFG.garch_pencere:]
    r = 100 * np.diff(np.log(x))
    if len(r) < 250:
        return {}
    res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    mu, om, al, be = (res.params[k] for k in ("mu", "omega", "alpha[1]", "beta[1]"))
    z = res.std_resid[np.isfinite(res.std_resid)]
    rng = np.random.default_rng(seed)
    s2 = np.full(yol, res.conditional_volatility[-1] ** 2)
    eps = np.full(yol, res.resid[-1])
    lp = np.full(yol, np.log(giris))
    durum = np.zeros(yol, int)                 # 0 açık, 1 stop, 2 H1 önce
    h2_ok = np.zeros(yol, bool)
    yollar = np.empty((gun, yol))
    for d in range(gun):
        s2 = om + al * eps ** 2 + be * s2
        eps = np.sqrt(s2) * rng.choice(z, yol)
        lp = lp + (mu + eps) / 100
        p = np.exp(lp)
        yollar[d] = p
        acik = durum == 0
        durum[acik & (p <= stop)] = 1
        durum[acik & (p >= h1)] = 2
        h2_ok |= (durum == 2) & (p >= h2)
    son = yollar[-1]
    sig_y = np.sqrt(res.forecast(horizon=gun).variance.values[-1].mean() * 252) / 100
    return {"p_h1": float((durum == 2).mean()), "p_stop": float((durum == 1).mean()),
            "p_h2": float(h2_ok.mean()), "vol_yillik": float(sig_y),
            "p05": float(np.percentile(son, 5)), "p50": float(np.percentile(son, 50)),
            "p95": float(np.percentile(son, 95)), "alpha_beta": float(al + be)}


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST + PERMÜTASYON + KALİBRASYON
# ─────────────────────────────────────────────────────────────────────────────
def _uygun_dizi(df: pd.DataFrame, m: pd.Series | None, sure: int) -> np.ndarray:
    n = len(df)
    ok = np.zeros(n, bool)
    ok[CFG.isinma:max(n - sure - 1, 0)] = True
    if m is not None:
        ok &= m.reindex(df.index).fillna(False).to_numpy(dtype=bool)
    return ok


def backtest(veri: dict[str, pd.DataFrame], uygun: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    kayit = []
    for s, df in veri.items():
        if len(df) < CFG.isinma + 30:
            continue
        y, st = setuplar(df)
        for ad, sinyal in st.items():
            sure = CFG.sure_banker if ad == "BANKER" else CFG.sure
            ok = _uygun_dizi(df, uygun.get(s) if uygun else None, sure)
            sonraki = 0
            for t in sorted(sinyal):
                if t < sonraki or not ok[t]:
                    continue
                stop, h1, h2, _ = sinyal[t]
                r = islem(y, t, stop, h1, h2, sure)
                if r is None:
                    continue
                c, a = y["c"][t], y["atr"][t]
                R0 = c - stop
                kayit.append({"setup": ad, "hisse": s, "t": t, "tarih": df.index[t], "R": r[0],
                              "h1_once": r[1], "m_atr": R0 / a, "k1": (h1 - c) / R0,
                              "k2": (h2 - c) / R0})
                sonraki = t + sure
    return pd.DataFrame(kayit)


def permutasyon(veri, uygun, isl: pd.DataFrame, n_perm: int | None = None, seed: int = 1) -> np.ndarray:
    """Her işlemi aynı hissede, aynı geometriyle rastgele bir uygun günde yeniden oyna."""
    n_perm = n_perm or CFG.n_perm
    rng = np.random.default_rng(seed)
    hazir = {}
    for s in isl["hisse"].unique():
        df = veri[s]
        y = yapi(df) if s not in hazir else hazir[s][0]
        hazir[s] = (y, {sr: np.flatnonzero(_uygun_dizi(df, uygun.get(s) if uygun else None, sr))
                        for sr in (CFG.sure, CFG.sure_banker)})
    ort = np.empty(n_perm)
    satirlar = isl[["hisse", "setup", "m_atr", "k1", "k2"]].to_numpy()
    for p in range(n_perm):
        rs = []
        for s, ad, m, k1, k2 in satirlar:
            y, gunler = hazir[s]
            sure = CFG.sure_banker if ad == "BANKER" else CFG.sure
            g = gunler[sure]
            if len(g) == 0:
                continue
            for _ in range(5):                # geçersiz girişte (gap vb.) yeniden çek
                j = int(rng.choice(g))
                c, a = y["c"][j], y["atr"][j]
                if not (np.isfinite(a) and a > 0):
                    continue
                R0 = m * a
                r = islem(y, j, c - R0, c + k1 * R0, c + k2 * R0, sure)
                if r is not None:
                    rs.append(r[0])
                    break
        ort[p] = np.mean(rs) if rs else np.nan
    return ort


def kalibrasyon(veri, isl: pd.DataFrame, seed: int = 2) -> dict:
    if isl.empty:
        return {}
    orn = isl.sample(min(CFG.kalibrasyon_ornek, len(isl)), random_state=seed)
    p, y_ = [], []
    for _, r in orn.iterrows():
        df = veri[r["hisse"]]
        t = int(r["t"])
        c = df["close"].to_numpy(float)[:t + 1]
        R0 = r["m_atr"] * atr(df, BK.atr_len).iloc[t]
        try:
            mc = monte_carlo(c, c[-1], c[-1] - R0, c[-1] + r["k1"] * R0, c[-1] + r["k2"] * R0,
                             yol=1500, seed=t)
        except Exception:  # noqa: BLE001
            continue
        if mc:
            p.append(mc["p_h1"])
            y_.append(float(r["h1_once"]))
    if len(p) < 20:
        return {}
    p, y_ = np.array(p), np.array(y_)
    brier = np.mean((p - y_) ** 2)
    taban = np.mean((y_.mean() - y_) ** 2)
    kutu = pd.cut(p, [0, 0.3, 0.45, 0.6, 1.0])
    tablo = pd.DataFrame({"tahmin": p, "gercek": y_}).groupby(kutu, observed=True).agg(
        n=("gercek", "size"), tahmin_ort=("tahmin", "mean"), gerceklesen=("gercek", "mean")).round(2)
    return {"n": len(p), "brier": brier, "taban_brier": taban,
            "beceri": 1 - brier / taban if taban > 0 else np.nan, "tablo": tablo}


def rapor_backtest(veri, uygun) -> str:
    isl = backtest(veri, uygun)
    out = [f"İşlem sayısı: {len(isl)}"]
    if isl.empty:
        return "\n".join(out + ["Hiç işlem yok."])
    orta = isl["tarih"].sort_values().iloc[len(isl) // 2]
    satir = []
    for ad in SETUPLAR:
        g = isl[isl["setup"] == ad]
        if len(g) < 10:
            satir.append({"setup": ad, "n": len(g), "KARAR": "YETERSİZ ÖRNEK"})
            continue
        perm = permutasyon(veri, uygun, g)
        perm = perm[np.isfinite(perm)]
        pm = perm.mean()
        pval = (1 + (perm >= g["R"].mean()).sum()) / (1 + len(perm))
        a1 = g[g["tarih"] < orta]["R"].mean()
        a2 = g[g["tarih"] >= orta]["R"].mean()
        gecti = pval < 0.05 and a1 > pm and a2 > pm
        satir.append({"setup": ad, "n": len(g), "win%": round((g["R"] > 0).mean() * 100, 1),
                      "ort_R": round(g["R"].mean(), 3), "perm_R": round(pm, 3),
                      "fark": round(g["R"].mean() - pm, 3), "p": round(pval, 3),
                      "alt1_R": round(a1, 3), "alt2_R": round(a2, 3),
                      "PF": round(g["R"][g["R"] > 0].sum() / (-g["R"][g["R"] < 0].sum() + 1e-9), 2),
                      "KARAR": "GEÇTİ ✓" if gecti else "GEÇEMEDİ ✗"})
    out.append(pd.DataFrame(satir).to_string(index=False))
    out.append("\nÖlçüt (önceden): p<0,05 (300 permütasyon, aynı hisse+geometri, rastgele gün) "
               "VE iki alt dönemde ort_R > perm_R")
    yil = isl.groupby([isl["setup"], pd.to_datetime(isl["tarih"]).dt.year])["R"].agg(["size", "mean"]).round(3)
    out.append("\nYIL YIL (n, ort_R):\n" + yil.unstack(0).to_string())
    out.append("\nMONTE CARLO KALİBRASYONU (H1 stoptan önce; geçmiş işlemlerden örnek):")
    for ad in SETUPLAR:
        k = kalibrasyon(veri, isl[isl["setup"] == ad])
        if not k:
            out.append(f"  {ad}: yetersiz örnek")
            continue
        out.append(f"  {ad}: n={k['n']} · Brier {k['brier']:.3f} (taban {k['taban_brier']:.3f}) · "
                   f"beceri {k['beceri']:+.2f}  (beceri>0: model taban orandan iyi)")
        out.append("    " + k["tablo"].to_string().replace("\n", "\n    "))
    return "\n".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# CANLI ALIM LİSTESİ
# ─────────────────────────────────────────────────────────────────────────────
def _tr_simdi() -> datetime:
    return datetime.now(timezone(timedelta(hours=3))).replace(tzinfo=None)


def _yarim_bari_at(veri):
    s = _tr_simdi()
    if s.hour * 60 + s.minute >= 18 * 60 + 10:
        return veri
    return {k: (d.iloc[:-1] if len(d) and d.index[-1].date() >= s.date() else d) for k, d in veri.items()}


def baglam(y: dict, t: int) -> dict:
    """Rapor için yapısal bağlam: yakın likidite, dolmamış FVG'ler, Fibonacci seviyeleri."""
    h, l, c = y["h"], y["l"], y["c"]
    H, L = y["sh"][t], y["sl_once_sh"][t]
    fib = {}
    if np.isfinite(H) and np.isfinite(L) and H > L:
        D = H - L
        fib = {"0.382": H - 0.382 * D, "0.5": H - 0.5 * D, "0.618": H - 0.618 * D,
               "0.786": H - 0.786 * D, "1.272": H + 0.272 * D, "1.618": H + 0.618 * D}
    alt_fvg = [f for f in fvg_listesi(h, l, max(0, t - 60), t) if f[1] < c[t]]
    tepe = sorted({round(x, 2) for x in y["sh"][max(0, t - 120):t + 1] if np.isfinite(x) and x > c[t]})
    return {"fib": fib, "fvg_alt": alt_fvg[-1] if alt_fvg else None,
            "likidite_ust": tepe[:2], "swing_dip": y["sl"][t]}


def canli(veri: dict[str, pd.DataFrame]) -> list[dict]:
    if not veri:
        return []
    son_gun = max(d.index[-1] for d in veri.values() if len(d))
    adaylar = []
    for s, df in veri.items():
        if len(df) < CFG.isinma or df.index[-1] < son_gun:
            continue
        y, st = setuplar(df)
        t = len(df) - 1
        for ad, sinyal in st.items():
            if t not in sinyal:
                continue
            stop, h1, h2, bilgi = sinyal[t]
            c = y["c"][t]
            try:
                mc = monte_carlo(y["c"], c, stop, h1, h2, seed=hash(s) % 2**31)
            except Exception as e:  # noqa: BLE001
                mc = {"hata": str(e)}
            R = c - stop
            p1 = mc.get("p_h1", np.nan)
            p2 = mc.get("p_h2", np.nan)
            ps = mc.get("p_stop", np.nan)
            k1, k2 = (h1 - c) / R, (h2 - c) / R
            # beklenen R (MC'den kaba): H1 olunca yarısı k1, kalanı H2 ya da başabaş
            eR = (p1 * (0.5 * k1 + 0.5 * (p2 / p1 if p1 > 0 else 0) * k2) - ps
                  if np.isfinite(p1) else np.nan)
            adaylar.append({"hisse": s, "setup": ad, "kapanis": c, "stop": stop, "h1": h1, "h2": h2,
                            "R": R, "k1": k1, "k2": k2, "mc": mc, "beklenen_R": eR,
                            "bilgi": bilgi, "baglam": baglam(y, t), "atr": y["atr"][t],
                            "tarih": df.index[t]})
    # Aynı hissede birden çok setup → en yüksek beklenen R'li tek kayıt
    tek: dict[str, dict] = {}
    for a in adaylar:
        if a["hisse"] not in tek or (a["beklenen_R"] or -9) > (tek[a["hisse"]]["beklenen_R"] or -9):
            tek[a["hisse"]] = a
    def _sira(a):
        d = DOGRULAMA.get(a["setup"]) or {}
        return (0 if d.get("gecti") else 1, -(a["beklenen_R"] if np.isfinite(a["beklenen_R"]) else -9))
    liste = sorted(tek.values(), key=_sira)[:CFG.maks_liste]
    kalan = CFG.sermaye
    for a in liste:
        lot = min(int(CFG.sermaye * CFG.risk_pct / a["R"]), int(CFG.sermaye * CFG.maks_poz_pct / a["kapanis"]),
                  int(max(kalan, 0) / a["kapanis"]))
        a["lot"] = max(lot, 0)
        kalan -= a["lot"] * a["kapanis"]
    return liste


def _f(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


ACIKLAMA = {"SUPURME": "Likidite süpürme + geri alım", "OTE_FVG": "BOS → Fibonacci OTE + FVG geri çekilme",
            "BANKER": "BANKER (dövülmüş + para girişi)"}


def rapor_md(liste: list[dict], tarih=None) -> str:
    tarih = tarih or (liste[0]["tarih"] if liste else _tr_simdi())
    l = [f"## 🟢 ALIM LİSTESİ — {pd.Timestamp(tarih):%d.%m.%Y} kapanışına göre", ""]
    if not liste:
        return "\n".join(l + ["**Bugün kurallara uyan alım setup'ı yok.**"])
    for a in liste:
        d = DOGRULAMA.get(a["setup"]) or {}
        durum = (f"✅ doğrulandı (p={d['p']})" if d.get("gecti")
                 else f"🧪 doğrulanmadı{' (p=' + str(d['p']) + ')' if d.get('p') is not None else ''}")
        mc, b = a["mc"], a["baglam"]
        l.append(f"### {a['hisse']} — {ACIKLAMA[a['setup']]} · {durum}")
        l.append(f"- **ALIŞ:** {_f(a['kapanis'])} TL (açılışta; açılış {_f(a['kapanis'] + 0.25 * a['R'])} üstündeyse alma)")
        l.append(f"- **STOP:** {_f(a['stop'])} TL (%{_f((a['stop'] / a['kapanis'] - 1) * 100)}) — yapısal")
        l.append(f"- **HEDEF 1:** {_f(a['h1'])} TL (+%{_f((a['h1'] / a['kapanis'] - 1) * 100)}, {a['k1']:.1f}R) → yarısını sat, stopu girişe çek")
        l.append(f"- **HEDEF 2:** {_f(a['h2'])} TL (+%{_f((a['h2'] / a['kapanis'] - 1) * 100)}, {a['k2']:.1f}R) → kalanı sat")
        if mc and "p_h1" in mc:
            l.append(f"- **Monte Carlo (GARCH, {CFG.mc_gun} gün, {CFG.mc_yol} senaryo):** H1 stoptan önce "
                     f"**%{mc['p_h1'] * 100:.0f}** · H2 %{mc['p_h2'] * 100:.0f} · stop %{mc['p_stop'] * 100:.0f} · "
                     f"beklenen **{a['beklenen_R']:+.2f}R**")
            l.append(f"- Fiyat aralığı ({CFG.mc_gun}. gün, %5–%50–%95): {_f(mc['p05'])} – {_f(mc['p50'])} – "
                     f"{_f(mc['p95'])} · GARCH yıllık oynaklık %{mc['vol_yillik'] * 100:.0f}")
        bag = []
        if b["likidite_ust"]:
            bag.append("üst likidite " + ", ".join(_f(x) for x in b["likidite_ust"]))
        if b["fvg_alt"]:
            bag.append(f"alttaki dolmamış FVG {_f(b['fvg_alt'][0])}–{_f(b['fvg_alt'][1])}")
        if b["fib"]:
            bag.append("Fib 0,618 " + _f(b["fib"]["0.618"]) + " · 1,272 " + _f(b["fib"]["1.272"])
                       + " · 1,618 " + _f(b["fib"]["1.618"]))
        if bag:
            l.append("- Yapı: " + " · ".join(bag))
        l.append(f"- Lot: **{a['lot']}** · risk ≈ {_f(a['lot'] * a['R'])} TL · pozisyon ≈ {_f(a['lot'] * a['kapanis'])} TL")
        l.append("")
    l.append("_Dürüst not (11.12.2026 doğrulaması, 604 hisse · 5 yıl): hiçbir setup'ın giriş günü, aynı "
             "stop/hedef yapısıyla rastgele bir günde girmekten anlamlı olarak iyi değil (🧪). Monte Carlo "
             "olasılıkları ise geçmiş işlemlerde kalibre çıktı, liste bu yüzden MC beklenen R'ye göre "
             "sıralı. Olasılıklar kapanış bazlıdır. Paper-trade ile izle, gerçek parada pozisyonu küçük tut._")
    return "\n".join(l)


# ─────────────────────────────────────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────────────────────────────────────
def _sentetik(n=900, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.021, n)))
    o = np.concatenate([[c[0]], c[:-1]]) * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.008, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.008, n)))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                         "volume": rng.integers(1e6, 5e6, n).astype(float)},
                        index=pd.date_range("2022-01-03", periods=n, freq="B"))


def selftest() -> None:
    print("ALIM MOTORU SELF-TEST\n" + "=" * 60)
    df = _sentetik()
    y, st = setuplar(df)
    print(f"[1] Setup'lar: " + ", ".join(f"{k}={len(v)}" for k, v in st.items()))
    # İleri-bakış: t'den sonraki veriyi değiştirmek t'deki sinyali/seviyeleri değiştirmemeli
    kes = 600
    df2 = df.copy()
    df2.iloc[kes + 1:] *= 1.7
    _, st2 = setuplar(df2)
    for k in SETUPLAR:
        a = {t: v[:3] for t, v in st[k].items() if t <= kes}
        b = {t: v[:3] for t, v in st2[k].items() if t <= kes}
        assert a.keys() == b.keys() and all(np.allclose(a[t], b[t]) for t in a), f"{k}: İLERİ-BAKIŞ"
    print("[2] İleri-bakış yok — gelecek fiyatlar geçmiş sinyalleri/seviyeleri değiştirmiyor")
    # Gap: stop altında açılış → zarar ≥ 1R
    y_ = {"o": np.array([100, 100, 90.]), "h": np.array([101, 101, 91.]), "l": np.array([99, 99, 89.]),
          "c": np.array([100, 100, 90.])}
    r = islem(y_, 0, 98, 104, 108, 15)
    assert r is not None and r[0] < -4, r
    print(f"[3] Gap stop OK ({r[0]:+.2f}R)")
    # FVG tanımı
    h = np.array([10, 11, 12, 13.0]); l = np.array([9, 10, 11.5, 12.5])
    assert fvg_listesi(h, l, 0, 3) == [(10.0, 11.5, 2), (11.0, 12.5, 3)]
    print("[4] FVG tespiti OK")
    # Monte Carlo
    mc = monte_carlo(df["close"].to_numpy(), df["close"].iloc[-1], df["close"].iloc[-1] * 0.95,
                     df["close"].iloc[-1] * 1.05, df["close"].iloc[-1] * 1.10, yol=2000)
    assert 0 <= mc["p_h1"] <= 1 and abs(mc["p_h1"] + mc["p_stop"] - 1) < 0.35
    assert mc["p05"] < mc["p50"] < mc["p95"] and mc["p_h2"] <= mc["p_h1"]
    print(f"[5] GARCH-MC OK — H1 %{mc['p_h1']*100:.0f}, stop %{mc['p_stop']*100:.0f}, "
          f"oynaklık %{mc['vol_yillik']*100:.0f}, α+β={mc['alpha_beta']:.2f}")
    # Backtest + permütasyon (rastgele veride anlamlı çıkmamalı)
    veri = {f"S{i}": _sentetik(seed=i) for i in range(25)}
    isl = backtest(veri)
    g = isl[isl["setup"] == "SUPURME"]
    perm = permutasyon(veri, None, g, n_perm=60)
    pval = (1 + (perm >= g["R"].mean()).sum()) / (1 + len(perm))
    print(f"[6] Backtest {len(isl)} işlem · SUPURME rastgele veride p={pval:.2f} (anlamlı OLMAMALI)")
    # Canlı
    liste = canli({k: v for k, v in list(veri.items())[:8]})
    print(f"[7] Canlı OK — {len(liste)} aday")
    print("\nTÜM TESTLER GEÇTİ ✓")


def istatistik_bolumu(veri: dict[str, pd.DataFrame], n: int = 10, defter: bool = True) -> str:
    """bist_lab modeli: en yüksek birleşik skorlu hisseler + seviyeler + MC; seçimleri deftere yazar."""
    import bist_lab as LB  # noqa: PLC0415
    model = LB.model_oku()
    if not model or not model.get("isaret"):
        return ""
    skor = LB.gunun_skorlari(veri, model)
    if skor.empty:
        return ""
    aktif = model.get("durum") == "AKTİF"
    tarih = max(d.index[-1] for d in veri.values() if len(d))
    l = [f"## 📈 İSTATİSTİK MODELİ — en yüksek skorlu {n} hisse "
         f"({'✅ AKTİF' if aktif else '🧪 ADAY — izleme'})",
         f"Model {model['tarih']} tarihli lab çalışmasından · kriterler: "
         + ", ".join(LB.ACIKLAMA.get(k, k) for k in model["isaret"]),
         f"Sınav dönemi: en iyi %10 dilimin 10 günlük net piyasa-üstü getirisi "
         f"{model.get('ust_dilim_net_fazla', float('nan')) * 100:+.2f}% · permütasyon p={model.get('perm_p', 1):.3f}", "",
         "| # | Hisse | Skor | Alış | Stop (2·ATR) | Hedef (+2·ATR) | MC hedef önce | Çıkış |",
         "|---|---|---|---|---|---|---|---|"]
    kayit = []
    for i, (h, sk) in enumerate(skor.head(n).items(), 1):
        d = veri[h]
        c, a_ = float(d["close"].iloc[-1]), float(atr(d, BK.atr_len).iloc[-1])
        stop, hedef_ = c - 2 * a_, c + 2 * a_
        try:
            mc = monte_carlo(d["close"].to_numpy(float), c, stop, hedef_, c + 4 * a_, gun=10, yol=3000)
            p = f"%{mc['p_h1'] * 100:.0f}"
        except Exception:  # noqa: BLE001
            p = "—"
        l.append(f"| {i} | **{h}** | {sk:.2f} | {_f(c)} | {_f(stop)} | {_f(hedef_)} | {p} | 10. iş günü kapanışı |")
        kayit.append({"tarih": str(pd.Timestamp(tarih).date()), "hisse": h, "skor": round(float(sk), 4),
                      "kapanis": round(c, 4), "durum": model.get("durum")})
    l.append("\n_Model 10 iş günlük piyasa-üstü getiriyi tahmin etmek için kuruldu: asıl çıkış 10. gün. "
             "Stop koruma amaçlıdır. Model her cumartesi yeniden sınanır; yayınlanan her seçimin gerçek sonucu ölçülür._")
    if defter:
        LB.defter_yaz(str(pd.Timestamp(tarih).date()), kayit)
    return "\n".join(l)


def main() -> None:
    ap = argparse.ArgumentParser(description="BIST alım motoru")
    ap.add_argument("--canli", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rapor", default=None)
    ap.add_argument("--haftalik", action="store_true", help="--canli: sonuna haftalık portföy bölümünü ekle")
    ap.add_argument("--tarih", default=None, help="--canli: bu günün KAPANIŞINA göre tara (YYYY-AA-GG; geçmiş tarama)")
    ap.add_argument("--sermaye", type=float, default=None)
    ap.add_argument("--bar", type=int, default=None)
    a = ap.parse_args()
    if a.sermaye:
        CFG.sermaye = a.sermaye
    if a.bar:
        BK.n_bars = a.bar
    if a.selftest:
        selftest()
    elif a.backtest:
        print("Veri indiriliyor (tüm BIST)...")
        veri = veri_getir(likit_filtre=False)
        print("\nBIST ALIM MOTORU — GERÇEK VERİ DOĞRULAMASI\n" + "=" * 78)
        print(rapor_backtest(veri, likidite_maskesi(veri)))
    elif a.canli:
        veri = veri_getir()
        if a.tarih:                           # geçmiş bir kapanışa göre tara: sonrası atılır
            kes = pd.Timestamp(a.tarih)
            veri = {k: d[d.index.normalize() <= kes] for k, d in veri.items()}
            veri = {k: d for k, d in veri.items() if len(d) and d.index[-1].normalize() == kes}
        else:
            veri = _yarim_bari_at(veri)
        liste = canli(veri)
        md = rapor_md(liste)
        try:
            ist = istatistik_bolumu(veri, defter=not a.tarih)
            if ist:
                md = ist + "\n\n---\n\n" + md
        except Exception as e:  # noqa: BLE001
            md += f"\n\n---\n_İstatistik modeli bölümü üretilemedi: {e}_"
        if a.haftalik:
            from haftalik_rapor import bolum_md  # noqa: PLC0415
            try:
                md += "\n\n" + bolum_md()
            except Exception as e:  # noqa: BLE001
                md += f"\n\n---\n_Haftalık bölüm üretilemedi: {e}_"
        print(md)
        if a.rapor:
            with open(a.rapor, "w", encoding="utf-8") as fh:
                fh.write(md)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
