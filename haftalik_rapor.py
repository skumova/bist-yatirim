"""
HAFTALIK BÖLÜM — yalnız BIST hisse senetleri (pazartesi sabah mailinin sonuna eklenir)
====================================================================================

  * Portföy takibi: data/yatirim_plani.json'daki HİSSE işlemleri → yatırılan, değer, K/Z
  * Bu ayın katkısı: aylık katkı, yatırımcının KENDİ hedef ağırlıklarına göre bölünür
    (hedefin altında kalan hisseye daha fazla) — kural yatırımcının, hesap sistemin
  * Dürüst kıyas: aynı tutarlar aynı günlerde XU100'e girseydi bugün ne olurdu

Fon, para piyasası, mevduat yok. Bu araç yatırım tavsiyesi vermez.

Plan dosyası örneği:
{
  "aylik_katki": 50000,
  "hedef": {"THYAO": 0.5, "ASELS": 0.5},
  "islemler": [{"tarih": "2026-12-15", "hisse": "THYAO", "adet": 50, "fiyat": 310.0}]
}
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

PLAN = "data/yatirim_plani.json"


def plan_oku(yol: str = PLAN) -> dict:
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as fh:
            return json.load(fh)
    return {"aylik_katki": 50000, "hedef": {}, "islemler": []}


def plan_hisseleri(plan: dict) -> list[str]:
    return sorted(set(plan.get("hedef", {})) | {i["hisse"] for i in plan.get("islemler", [])})


def fiyatlar(semboller: list[str], n_bars: int = 400) -> dict[str, pd.Series]:
    from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
    tv = TvDatafeed()
    out = {}
    for s in ["XU100", *semboller]:
        try:
            d = tv.get_hist(s, exchange="BIST", interval=Interval.in_daily, n_bars=n_bars)
            if d is not None and len(d):
                x = d["close"].copy()
                x.index = pd.to_datetime(x.index).normalize()
                out[s] = x
        except Exception as e:  # noqa: BLE001
            print(f"{s} alınamadı: {e}")
    return out


def durum(plan: dict, px: dict[str, pd.Series]) -> dict:
    isl = pd.DataFrame(plan.get("islemler", []))
    if isl.empty:
        return {"bos": True}
    isl["tarih"] = pd.to_datetime(isl["tarih"])
    isl["tutar"] = isl["adet"] * isl["fiyat"]
    satir = []
    for h, g in isl.groupby("hisse"):
        s = px.get(h, pd.Series(dtype=float)).dropna()
        son = float(s.iloc[-1]) if len(s) else np.nan
        adet, maliyet = g["adet"].sum(), g["tutar"].sum()
        satir.append({"hisse": h, "adet": adet, "maliyet": maliyet, "son": son,
                      "deger": adet * son, "kz%": (adet * son / maliyet - 1) * 100})
    t = pd.DataFrame(satir)
    deger = t["deger"].sum()
    t["agirlik%"] = t["deger"] / deger * 100
    t["hedef%"] = t["hisse"].map(lambda h: plan.get("hedef", {}).get(h, 0) * 100)
    xu = px.get("XU100", pd.Series(dtype=float)).dropna()
    xu_deger = np.nan
    if len(xu):
        pay = sum(r["tutar"] / xu[xu.index <= r["tarih"]].iloc[-1]
                  for _, r in isl.iterrows() if (xu.index <= r["tarih"]).any())
        xu_deger = pay * xu.iloc[-1]
    return {"bos": False, "tablo": t, "yatirim": t["maliyet"].sum(), "deger": deger, "xu100": xu_deger}


def bu_ay(plan: dict, d: dict, px: dict[str, pd.Series]) -> pd.DataFrame:
    hedef, katki = plan.get("hedef", {}), float(plan.get("aylik_katki", 0))
    if not hedef or katki <= 0:
        return pd.DataFrame()
    mevcut = {} if d.get("bos") else dict(zip(d["tablo"]["hisse"], d["tablo"]["deger"].fillna(0)))
    toplam = sum(mevcut.values()) + katki
    eksik = {h: max(w * toplam - mevcut.get(h, 0), 0) for h, w in hedef.items()}
    top = sum(eksik.values())
    satir = []
    for h, w in hedef.items():
        tl = eksik[h] / top * katki if top > 0 else w * katki
        son = px.get(h, pd.Series(dtype=float)).dropna()
        f = float(son.iloc[-1]) if len(son) else np.nan
        satir.append({"hisse": h, "tutar": tl, "fiyat": f,
                      "lot": int(tl // f) if np.isfinite(f) and f > 0 else 0, "hedef%": w * 100})
    return pd.DataFrame(satir)


def _f(x, d=1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _getiri(s: pd.Series, gun: int) -> float:
    s = s.dropna()
    o = s[s.index <= s.index[-1] - pd.Timedelta(days=gun)] if len(s) else s
    return s.iloc[-1] / o.iloc[-1] - 1 if len(o) else np.nan


def bolum_md(plan: dict | None = None, px: dict[str, pd.Series] | None = None) -> str:
    plan = plan or plan_oku()
    px = px if px is not None else fiyatlar(plan_hisseleri(plan))
    d = durum(plan, px)
    l = ["---", "## 📅 HAFTALIK BÖLÜM — hisse portföyün"]
    xu = px.get("XU100")
    if xu is not None and len(xu):
        l.append(f"XU100: 1 hafta %{_f(_getiri(xu, 7) * 100)} · 1 ay %{_f(_getiri(xu, 30) * 100)} · "
                 f"12 ay %{_f(_getiri(xu, 365) * 100)}")
    if d.get("bos"):
        l.append("\nHenüz alım kaydı yok. Aldığın hisseleri (tarih, hisse, adet, fiyat) ve hedef "
                 "ağırlıklarını yazınca takip ve aylık dağılım burada başlar.")
    else:
        l.append("\n| Hisse | Adet | Yatırılan TL | Değer TL | K/Z % | Ağırlık % | Hedef % |\n|---|---|---|---|---|---|---|")
        for _, r in d["tablo"].iterrows():
            l.append(f"| {r['hisse']} | {_f(r['adet'], 0)} | {_f(r['maliyet'], 0)} | {_f(r['deger'], 0)} | "
                     f"{_f(r['kz%'])} | {_f(r['agirlik%'])} | {_f(r['hedef%'])} |")
        l.append(f"\n**Toplam:** yatırılan {_f(d['yatirim'], 0)} TL → değer {_f(d['deger'], 0)} TL "
                 f"(%{_f((d['deger'] / d['yatirim'] - 1) * 100)})")
        if np.isfinite(d["xu100"]):
            fark = d["deger"] - d["xu100"]
            l.append(f"**Aynı tutarlar aynı günlerde XU100'e girseydi:** {_f(d['xu100'], 0)} TL → "
                     f"seçimlerin endekse göre **{'+' if fark >= 0 else ''}{_f(fark, 0)} TL**")
    b = bu_ay(plan, d, px)
    l.append(f"\n**Bu ayın katkısı ({_f(plan.get('aylik_katki', 0), 0)} TL), senin hedef ağırlıklarına göre:**")
    if b.empty:
        l.append("Hedef ağırlık tanımlanmadı.")
    else:
        l.append("| Hisse | Tutar TL | Son fiyat | ≈ Lot | Hedef % |\n|---|---|---|---|---|")
        for _, r in b.iterrows():
            l.append(f"| {r['hisse']} | {_f(r['tutar'], 0)} | {_f(r['fiyat'], 2)} | {r['lot']} | {_f(r['hedef%'])} |")
    return "\n".join(l)


if __name__ == "__main__":
    print(bolum_md())
