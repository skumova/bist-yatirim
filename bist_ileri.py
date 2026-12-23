"""
BIST-TREND İLERİ TEST — "piyasa trendi düşünce nakde geç" (KTS-v2'nin BIST karşılığı), KAĞIT ÜZERİNDE
=====================================================================================================

Neden ileri test? 2024–2026 verisi lab portföy testinde zaten görüldü; bu kural o veride sınanırsa
sonuç güvenilmez olur. Bu yüzden kural BUGÜN (23.12.2026) sabitlendi ve yalnız bundan sonraki
günlerle ölçülür. Hiçbir parametre sonuca bakılarak değiştirilmez: değişirse spec hash'i değişir,
rapor "ileri test geçersiz" der.

ÖN-KAYIT
--------
* Maruziyet (her gün, kapanışla): XU100 kapanışı SMA20/50/100/200 üstünde mi → oy oranı (0, ¼, ½, ¾, 1)
  × min(1, %30 / 30 günlük yıllık oynaklık). Değişim %5'ten küçükse eski maruziyet korunur.
* Hisseler: İstatistik Lab skorunun ilk 10'u, eşit ağırlık; 10 işlem gününde bir yenilenir.
* Kalan kısım nakit (getirisi 0 sayılır — faiz/fon yok).
* Uygulama: d kapanışı kararı d+1 kapanışından itibaren geçerli (kapanıştan kapanışa; 1 gün gecikme).
  Maliyet: maruziyet ve hisse değişimine taraf başı %0,13.
* Kıyaslar: (1) XU100 al-tut, (2) aynı 10 hisse, nakde hiç geçmeden (maruziyet = 1).
* Karar tarihi 2027-06-30. GEÇER: toplam getiri > 0 VE > XU100 al-tut VE maks. düşüş XU100'ünkinden sığ.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

SPEC = {"ad": "BIST-TREND-v1", "baslangic": "2026-12-24", "karar": "2027-06-30",
        "pencereler": [20, 50, 100, 200], "hedef_vol": 0.30, "vol_pencere": 30, "bant": 0.05,
        "n_hisse": 10, "yenileme_gun": 10, "maliyet_taraf": 0.0013}
SPEC_HASH = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()[:12]
KLASOR = "data/ileri"
DEFTER = f"{KLASOR}/bist_trend_defter.csv"
KILIT = f"{KLASOR}/bist_trend_spec.json"


def xu100(n=400) -> pd.Series | None:
    try:
        from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
        d = TvDatafeed().get_hist("XU100", exchange="BIST", interval=Interval.in_daily, n_bars=n)
        return d["close"].rename("xu100") if d is not None and len(d) else None
    except Exception as e:  # noqa: BLE001
        print("XU100 alınamadı:", e)
        return None


def maruziyet(c: pd.Series) -> pd.Series:
    oy = sum((c > c.rolling(n, min_periods=n).mean()).astype(float) for n in SPEC["pencereler"]) / len(SPEC["pencereler"])
    vol = np.log(c).diff().rolling(SPEC["vol_pencere"]).std() * np.sqrt(252)
    return (oy * np.minimum(1.0, SPEC["hedef_vol"] / vol)).fillna(0.0).clip(0, 1)


def _kilit() -> tuple[bool, str]:
    os.makedirs(KLASOR, exist_ok=True)
    if not os.path.exists(KILIT):
        json.dump({"spec_hash": SPEC_HASH, "spec": SPEC}, open(KILIT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return True, ""
    k = json.load(open(KILIT, encoding="utf-8"))
    return (k["spec_hash"] == SPEC_HASH), f"kilit {k['spec_hash']} ≠ kod {SPEC_HASH}"


def gunluk(veri: dict[str, pd.DataFrame], lab_skor: pd.Series | None, tarih, xu: pd.Series | None = None) -> str:
    """Bugünün kararını deftere yazar, karneyi hesaplar, e-posta bölümünü döndürür."""
    ok, msg = _kilit()
    tarih = pd.Timestamp(tarih).normalize()
    if tarih < pd.Timestamp(SPEC["baslangic"]) - pd.Timedelta(days=1):
        return ""
    xu = xu if xu is not None else xu100()
    if xu is None or lab_skor is None or lab_skor.empty:
        return "## 🧭 BIST-TREND ileri test\n_Bugün veri eksik (XU100 ya da lab skoru) — kayıt atlandı._"
    xu.index = pd.to_datetime(xu.index).normalize(); xu = xu[xu.index <= tarih]
    m_ham = float(maruziyet(xu).iloc[-1])
    D = pd.read_csv(DEFTER) if os.path.exists(DEFTER) else pd.DataFrame(columns=["tarih", "maruziyet", "hisseler", "xu100", "son_yenileme"])
    D = D[D["tarih"] != str(tarih.date())]
    if len(D):
        onceki = D.iloc[-1]
        m = float(onceki["maruziyet"]) if abs(m_ham - float(onceki["maruziyet"])) < SPEC["bant"] and m_ham > 0 else m_ham
        gun_say = int((pd.to_datetime(D["tarih"]) > pd.Timestamp(onceki["son_yenileme"])).sum()) + 1
        if gun_say >= SPEC["yenileme_gun"]:
            hisseler, son_y = ",".join(lab_skor.head(SPEC["n_hisse"]).index), str(tarih.date())
        else:
            hisseler, son_y = onceki["hisseler"], onceki["son_yenileme"]
    else:
        m, hisseler, son_y = m_ham, ",".join(lab_skor.head(SPEC["n_hisse"]).index), str(tarih.date())
    D = pd.concat([D, pd.DataFrame([{"tarih": str(tarih.date()), "maruziyet": round(m, 4), "hisseler": hisseler,
                                     "xu100": float(xu.iloc[-1]), "son_yenileme": son_y}])], ignore_index=True)
    D.to_csv(DEFTER, index=False)
    k = karne(D, veri)
    y = lambda x: f"%{100 * x:+.1f}"
    L = ["## 🧭 BIST-TREND ileri test (kâğıt üzerinde — gerçek işlem değil)",
         f"Kural 23.12.2026'da sabitlendi · spec `{SPEC_HASH}` · karar {pd.Timestamp(SPEC['karar']):%d.%m.%Y}"
         + ("" if ok else f" · ⛔ **SPEC DEĞİŞTİ ({msg}) — ileri test geçersiz**"), "",
         f"**Bugünkü maruziyet: %{100 * m:.0f} hisse / %{100 * (1 - m):.0f} nakit** · XU100 trend oyu "
         f"{int(sum(xu.iloc[-1] > xu.rolling(n).mean().iloc[-1] for n in SPEC['pencereler']))}/4", "",
         f"Sepet ({son_y} itibarıyla, eşit ağırlık): {hisseler.replace(',', ', ')}", ""]
    if k:
        L += ["| | Getiri | Maks. düşüş |", "|---|---|---|",
              f"| **BIST-TREND** | {y(k['trend'])} | {y(k['trend_dd'])} |",
              f"| Aynı sepet, nakitsiz | {y(k['sepet'])} | {y(k['sepet_dd'])} |",
              f"| XU100 al-tut | {y(k['xu'])} | {y(k['xu_dd'])} |", "",
              f"_{k['gun']} işlem günü ölçüldü. Karar tarihinde geçme şartı: getiri > 0, XU100'den iyi ve düşüşü XU100'den sığ._"]
    else:
        L += ["_Karne en az 2 kayıtlı günden sonra başlar._"]
    return "\n".join(L)


def karne(D: pd.DataFrame, veri: dict[str, pd.DataFrame]) -> dict | None:
    if len(D) < 3:
        return None
    D = D.copy(); D["tarih"] = pd.to_datetime(D["tarih"])
    C = pd.DataFrame({s: d["close"] for s, d in veri.items()}); C.index = pd.to_datetime(C.index).normalize()
    R = C.pct_change(fill_method=None)
    xu = D.set_index("tarih")["xu100"]
    gun = D["tarih"].tolist()
    tr, sp, xr = [], [], []
    for i in range(1, len(gun) - 1):                       # karar gun[i-1] → getiri gun[i] → gun[i+1]
        dec, t = D.iloc[i - 1], gun[i + 1]
        h = [s for s in str(dec["hisseler"]).split(",") if s in R.columns]
        r = float(R.loc[t, h].fillna(0).mean()) if (h and t in R.index) else 0.0
        degisti = (i >= 2 and dec["hisseler"] != D.iloc[i - 2]["hisseler"])
        dm = abs(float(dec["maruziyet"]) - (float(D.iloc[i - 2]["maruziyet"]) if i >= 2 else 0.0))
        cost = SPEC["maliyet_taraf"] * (dm + (2 * float(dec["maruziyet"]) if degisti else 0.0))
        tr.append(float(dec["maruziyet"]) * r - cost); sp.append(r)
        xr.append(float(xu.iloc[i + 1] / xu.iloc[i] - 1))
    if not tr:
        return None
    f = lambda a: (float(np.prod(1 + np.array(a)) - 1), float(((np.cumprod(1 + np.array(a)) / np.maximum.accumulate(np.cumprod(1 + np.array(a)))) - 1).min()))
    (t1, t2), (s1, s2), (x1, x2) = f(tr), f(sp), f(xr)
    return {"gun": len(tr), "trend": t1, "trend_dd": t2, "sepet": s1, "sepet_dd": s2, "xu": x1, "xu_dd": x2}
