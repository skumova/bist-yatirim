"""
KARNE — yayınlanan her seçimin GERÇEKLEŞEN sonucu ve modelin haftadan haftaya gelişimi
=====================================================================================
Kaynak: data/lab/yayin_gecmisi.csv (her akşam raporda yayınlanan hisseler; kaynak = model / setup)
        data/lab/lab_gecmisi.csv   (her cumartesi lab sonucunun özeti)

Ölçüm (önceden sabit, değiştirilmez):
  * Giriş  : yayın gününden SONRAKİ işlem gününün açılışı (gerçekte alınabilecek ilk fiyat)
  * Çıkış  : girişten 10 işlem günü sonraki açılış (modelin ufku); dolmadıysa "açık" (son kapanışla)
  * Kıyas  : aynı giriş–çıkış günleri arasında XU100
  * Fark   : hisse getirisi − XU100 getirisi − %0,26 maliyet
Çıktı: rapora eklenecek markdown + data/karne.md (her zaman güncel, depoda okunur).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

DEFTER = "data/lab/yayin_gecmisi.csv"
LAB_GECMIS = "data/lab/lab_gecmisi.csv"
KARNE_MD = "data/karne.md"
UFUK = 10
MALIYET = 0.0026


def _f(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%".replace(".", ",")


def sonuclar(defter: pd.DataFrame, fiyat: dict[str, pd.DataFrame], xu100: pd.DataFrame) -> pd.DataFrame:
    satir = []
    xu100 = xu100.copy()
    xu100.index = pd.DatetimeIndex(xu100.index).normalize()
    xo = xu100["open"]
    for _, r in defter.iterrows():
        d = fiyat.get(r["hisse"])
        t = pd.Timestamp(r["tarih"]).normalize()
        if d is None or d.empty:
            continue
        d = d.copy()
        d.index = pd.DatetimeIndex(d.index).normalize()
        sonra = d.index[d.index > t]
        if len(sonra) == 0:
            satir.append({**r, "durum_s": "bekliyor"})
            continue
        gi = sonra[0]
        giris = float(d.loc[gi, "open"])
        k = d.index.get_loc(gi)
        if k + UFUK < len(d):
            ci, cikis, durum = d.index[k + UFUK], float(d["open"].iloc[k + UFUK]), "kapandı"
        else:
            ci, cikis, durum = d.index[-1], float(d["close"].iloc[-1]), "açık"
        xg = xo[xo.index >= gi]
        xc = xo[xo.index <= ci] if durum == "kapandı" else xu100["close"]
        if xg.empty or xc.empty:
            continue
        getiri = cikis / giris - 1
        xu = float(xc.iloc[-1]) / float(xg.iloc[0]) - 1
        satir.append({**r, "giris_tarih": gi.date(), "giris": giris, "cikis": cikis, "getiri": getiri,
                      "xu100": xu, "fark": getiri - xu - MALIYET, "durum_s": durum})
    return pd.DataFrame(satir)


def ozet_md(s: pd.DataFrame, lab: pd.DataFrame | None, kisa: bool = False) -> str:
    if s.empty or "getiri" not in s:
        return "## 📒 KARNE\nHenüz ölçülebilir seçim yok."
    l = ["## 📒 KARNE — yayınlanan seçimlerin gerçek sonucu"]
    for kaynak, g in s.groupby(s.get("kaynak", pd.Series("model", index=s.index)).fillna("model")):
        k = g[g["durum_s"] == "kapandı"]
        a = g[g["durum_s"] == "açık"]
        ad = "İstatistik modeli (ilk 10)" if kaynak == "model" else "Setup listesi"
        if len(k):
            l.append(f"**{ad} — 10 günü dolan {len(k)} seçim:** ortalama {_f(k['getiri'].mean())} · "
                     f"XU100 {_f(k['xu100'].mean())} · **piyasadan fark {_f(k['fark'].mean())}** · "
                     f"piyasayı geçen %{(k['fark'] > 0).mean() * 100:.0f}")
        else:
            l.append(f"**{ad}:** 10 günü dolan seçim yok henüz.")
        if len(a):
            l.append(f"  Açık {len(a)} seçim (anlık): ortalama {_f(a['getiri'].mean())} · XU100 {_f(a['xu100'].mean())} · "
                     f"fark {_f(a['fark'].mean())}")
    if kisa:
        return "\n".join(l)
    s2 = s[s["durum_s"].isin(["kapandı", "açık"])].copy()
    s2["hafta"] = pd.to_datetime(s2["tarih"]).dt.to_period("W").dt.start_time.dt.date
    h = s2.groupby(["hafta"]).agg(n=("fark", "size"), getiri=("getiri", "mean"), xu100=("xu100", "mean"),
                                  fark=("fark", "mean"), gecen=("fark", lambda x: (x > 0).mean()))
    l.append("\n**Haftalara göre (yayın haftası):**\n\n| Hafta | Seçim | Ort. getiri | XU100 | Fark | Geçen % |\n|---|---|---|---|---|---|")
    for w, r in h.iterrows():
        l.append(f"| {w} | {int(r['n'])} | {_f(r['getiri'])} | {_f(r['xu100'])} | {_f(r['fark'])} | %{r['gecen'] * 100:.0f} |")
    k = s2[s2["durum_s"] == "kapandı"].sort_values("fark")
    if len(k) >= 4:
        l.append("\nEn iyi 3: " + ", ".join(f"{r.hisse} {_f(r.fark)}" for r in k.tail(3)[::-1].itertuples())
                 + " · En kötü 3: " + ", ".join(f"{r.hisse} {_f(r.fark)}" for r in k.head(3).itertuples()))
    if lab is not None and len(lab):
        l.append("\n**Model gelişimi (her cumartesi lab):**\n\n| Tarih | Durum | Kriter | Sınav t | En iyi %10 (10g net) | Perm. p | Canlı fark |\n|---|---|---|---|---|---|---|")
        for _, r in lab.tail(8).iterrows():
            l.append(f"| {r['tarih']} | {r['durum']} | {int(r['n_kriter'])} | {r['skor_t_sinav']:+.2f} | "
                     f"{_f(r['ust_dilim_net'])} | {r['perm_p']:.3f} | {_f(r.get('canli_ort', np.nan))} |")
    l.append("\n_Giriş: yayından sonraki gün açılış · çıkış: 10 işlem günü sonra açılış · fark = getiri − XU100 − %0,26 maliyet._")
    return "\n".join(l)


def karne(fiyat: dict[str, pd.DataFrame], xu100: pd.DataFrame | None, kisa: bool = False) -> str:
    if not os.path.exists(DEFTER) or xu100 is None or xu100.empty:
        return ""
    d = pd.read_csv(DEFTER)
    if "kaynak" not in d:
        d["kaynak"] = "model"
    eksik = [h for h in d["hisse"].unique() if h not in fiyat]
    if eksik:
        fiyat = {**fiyat, **_indir(eksik)}
    s = sonuclar(d, fiyat, xu100)
    lab = pd.read_csv(LAB_GECMIS) if os.path.exists(LAB_GECMIS) else None
    tam = ozet_md(s, lab, kisa=False)
    with open(KARNE_MD, "w", encoding="utf-8") as fh:
        fh.write(tam + "\n")
    return ozet_md(s, lab, kisa=True) if kisa else tam


def _indir(semboller: list[str], n: int = 200) -> dict[str, pd.DataFrame]:
    try:
        from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {}
    tv, out = TvDatafeed(), {}
    for s in semboller:
        try:
            x = tv.get_hist(s, exchange="BIST", interval=Interval.in_daily, n_bars=n)
            if x is not None and len(x):
                x.index = pd.to_datetime(x.index).normalize()
                out[s] = x[["open", "high", "low", "close", "volume"]]
        except Exception:  # noqa: BLE001
            pass
    return out


def xu100_indir(n: int = 200) -> pd.DataFrame | None:
    return _indir(["XU100"], n).get("XU100")


if __name__ == "__main__":
    print(karne({}, xu100_indir()))
