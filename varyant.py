"""
VARYANT DENEMESİ — her gün aynı tarama, birden çok varyant; her liste 20 iş günü sonunda ölçülür
==============================================================================================
Amaç: deneme dönemi sonunda (data/lab/dondur.json) EN DOĞRU varyantı gerçek sonuçla seçip
sistemi ona göre standartlaştırmak.

Varyantlar (her akşam her biri 10 hisse, data/lab/varyant_defter.csv):
  C_notr    çekirdek model, büyüklük-nötr (maildeki ana liste)          · ertesi açılış
  C_ham     çekirdek model, ham skor (büyük hisselere eğilimli)         · ertesi açılış
  P_hemen   yüksek potansiyel modeli                                    · ertesi açılış
  P_kirilim aynı potansiyel listesi, ama yalnız 10 gün içinde 20g zirve hacimli kırılırsa · kırılım ertesi açılış
  C_golge / P_golge  her cumartesi yeniden öğrenen (gölge) modelin listeleri — "sabit mi, sürekli öğrenen mi?"

Ölçüm (önceden sabit): girişten 20 iş günü; önce +%20 → HEDEF, önce −%10 → STOP (aynı gün: STOP);
getiri = hedef/stop fiyatından çıkış, ikisi de olmazsa 20. gün açılışı; fark = getiri − aynı dönemde XU100 − %0,26 maliyet.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

DEFTER = "data/lab/varyant_defter.csv"
KARNE = "data/varyant_karne.md"
UFUK = 20
HEDEF, STOP = 0.20, 0.10
TETIK_GUN = 10
MALIYET = 0.0026
AD = {"C_notr": "Çekirdek · büyüklük-nötr (ana liste)", "C_ham": "Çekirdek · ham",
      "P_hemen": "Yüksek potansiyel · hemen al", "P_kirilim": "Yüksek potansiyel · kırılımda al",
      "C_golge": "Çekirdek · sürekli öğrenen (gölge)", "P_golge": "Potansiyel · sürekli öğrenen (gölge)"}


def kaydet(veri: dict[str, pd.DataFrame], tarih, n: int = 10) -> None:
    import bist_lab as LB  # noqa: PLC0415
    sabit = LB.model_oku()
    golge = LB.model_oku(LB.MODEL_ADAY) if LB.dondurma() and os.path.exists(LB.MODEL_ADAY) else None
    listeler = {}
    if sabit and sabit.get("isaret"):
        listeler["C_notr"] = LB.gunun_skorlari(veri, sabit, "notr")
        listeler["C_ham"] = LB.gunun_skorlari(veri, sabit, "ham")
        p = LB.gunun_potansiyel(veri, sabit)
        listeler["P_hemen"] = listeler["P_kirilim"] = p
    if golge and golge.get("isaret"):
        listeler["C_golge"] = LB.gunun_skorlari(veri, golge)
        listeler["P_golge"] = LB.gunun_potansiyel(veri, golge)
    t = str(pd.Timestamp(tarih).date())
    satir = []
    for v, s in listeler.items():
        for i, (h, sk) in enumerate(s.head(n).items(), 1):
            d = veri[h]
            satir.append({"tarih": t, "varyant": v, "sira": i, "hisse": h, "skor": round(float(sk), 4),
                          "kapanis": round(float(d["close"].iloc[-1]), 4),
                          "tetik_fiyat": round(float(d["high"].iloc[-20:].max()), 4),
                          "tetik_hacim": round(float(d["volume"].iloc[-20:].mean()) * 1.5, 0)})
    if not satir:
        return
    yeni = pd.DataFrame(satir)
    if os.path.exists(DEFTER):
        eski = pd.read_csv(DEFTER)
        yeni = pd.concat([eski[eski["tarih"] != t], yeni], ignore_index=True)
    yeni.to_csv(DEFTER, index=False)


def _olc(d: pd.DataFrame, gi: int):
    """gi: giriş satırı (açılış). Stop/hedef gerçekleşirse o fiyattan çıkılır (boşlukla açılırsa açılıştan).
    Dönüş: (durum, getiri, çıkış satırı, tamam)"""
    e = float(d["open"].iloc[gi])
    for j in range(gi, min(gi + UFUK, len(d))):
        o, lo, hi = float(d["open"].iloc[j]), float(d["low"].iloc[j]), float(d["high"].iloc[j])
        if lo <= e * (1 - STOP):
            return "STOP", min(o, e * (1 - STOP)) / e - 1, j, True
        if hi >= e * (1 + HEDEF):
            return "HEDEF", max(o, e * (1 + HEDEF)) / e - 1, j, True
    if gi + UFUK < len(d):
        return "SÜRE", float(d["open"].iloc[gi + UFUK]) / e - 1, gi + UFUK, True
    return "açık", float(d["close"].iloc[-1]) / e - 1, len(d) - 1, False


def sonuclar(fiyat: dict[str, pd.DataFrame], xu: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(DEFTER):
        return pd.DataFrame()
    xu = xu.copy()
    xu.index = pd.DatetimeIndex(xu.index).normalize()
    df = pd.read_csv(DEFTER)
    out = []
    for r in df.itertuples():
        d = fiyat.get(r.hisse)
        if d is None or d.empty:
            continue
        d = d.copy()
        d.index = pd.DatetimeIndex(d.index).normalize()
        t = pd.Timestamp(r.tarih).normalize()
        sonra = np.where(d.index > t)[0]
        if not len(sonra):
            continue
        gi = int(sonra[0])
        if r.varyant == "P_kirilim":
            gi = None
            for j in sonra[:TETIK_GUN]:
                if d["close"].iloc[j] > r.tetik_fiyat and d["volume"].iloc[j] > r.tetik_hacim:
                    gi = int(j) + 1
                    break
            if gi is None or gi >= len(d):
                bitti = len(sonra) >= TETIK_GUN
                out.append({**r._asdict(), "durum": "tetiklenmedi" if bitti else "tetik bekliyor", "tamam": bitti})
                continue
        durum, getiri, ci, tamam = _olc(d, gi)
        gt, ct = d.index[gi], d.index[ci]
        xg = xu["open"][xu.index >= gt]
        xc = xu["open"][xu.index <= ct] if tamam else xu["close"]
        x = float(xc.iloc[-1]) / float(xg.iloc[0]) - 1 if len(xg) and len(xc) else np.nan
        out.append({**r._asdict(), "durum": durum, "getiri": getiri, "xu100": x,
                    "fark": getiri - x - MALIYET, "tamam": tamam})
    return pd.DataFrame(out)


def _f(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.2f}%".replace(".", ",")


def ozet_md(s: pd.DataFrame, kisa: bool = False) -> str:
    l = ["## 🧪 VARYANT DENEMESİ — hangi yöntem gerçekte kazandırıyor? (20 iş günü ufku)"]
    if s.empty:
        return l[0] + "\nHenüz kayıt yok."
    l += ["", "| Varyant | Biten | Hedef (+%20) | Stop (−%10) | Ort. getiri | XU100'e fark | Geçen % | Açık (anlık fark) |",
          "|---|---|---|---|---|---|---|---|"]
    for v in [x for x in AD if x in set(s["varyant"])]:
        g = s[s["varyant"] == v]
        b = g[(g["tamam"] == True) & g["getiri"].notna()]  # noqa: E712
        a = g[(g["tamam"] == False) & g.get("getiri", pd.Series(dtype=float)).notna()]  # noqa: E712
        tet = (g["durum"] == "tetiklenmedi").sum()
        ek = f" · tetiklenmeyen {tet}" if v == "P_kirilim" and tet else ""
        if len(b):
            l.append(f"| {AD[v]}{ek} | {len(b)} | %{(b['durum'] == 'HEDEF').mean() * 100:.0f} | "
                     f"%{(b['durum'] == 'STOP').mean() * 100:.0f} | {_f(b['getiri'].mean())} | **{_f(b['fark'].mean())}** | "
                     f"%{(b['fark'] > 0).mean() * 100:.0f} | {len(a)} ({_f(a['fark'].mean()) if len(a) else '—'}) |")
        else:
            l.append(f"| {AD[v]}{ek} | 0 | — | — | — | — | — | {len(a)} ({_f(a['fark'].mean()) if len(a) else '—'}) |")
    if not kisa:
        l.append("\n_Her liste kendi 20 iş günü dolunca ölçülür. Giriş: ertesi açılış (kırılım varyantında kırılımın "
                 "ertesi açılışı). Deneme sonunda en yüksek XU100 farkını istikrarlı veren varyant standart olur._")
    return "\n".join(l)


def karne(fiyat, xu, kisa=False) -> str:
    if not os.path.exists(DEFTER) or xu is None or xu.empty:
        return ""
    import bist_karne as KR  # noqa: PLC0415
    hisseler = pd.read_csv(DEFTER)["hisse"].unique()
    eksik = [h for h in hisseler if h not in fiyat]
    if eksik:
        fiyat = {**fiyat, **KR._indir(eksik)}
    s = sonuclar(fiyat, xu)
    tam = ozet_md(s)
    with open(KARNE, "w", encoding="utf-8") as fh:
        fh.write(tam + "\n")
    return ozet_md(s, kisa) if kisa else tam


# ---------------------------------------------------------------------------------------------
# SEÇİM KURALI (30.12.2026'da onaylandı, data/lab/secim_kurali.md) — karar günü otomatik uygulanır
# ---------------------------------------------------------------------------------------------
KURAL = "data/lab/secim_kurali.json"
SONUC_MD = "data/lab/secim_sonucu.md"
SONUC_JSON = "data/lab/secim_sonucu.json"


def _kural() -> dict:
    import json  # noqa: PLC0415
    with open(KURAL, encoding="utf-8") as fh:
        return json.load(fh)


def _gun_ort(g: pd.DataFrame) -> pd.Series:
    """Her günün listesinin ortalama farkı (günler eşit ağırlık)."""
    return g.groupby("tarih")["fark"].mean()


def _degerlendir(g: pd.DataFrame, K: dict) -> dict:
    g = g[(g["tamam"] == True) & g["fark"].notna()] if len(g) and "fark" in g else g.iloc[0:0]  # noqa: E712
    r = {"gun": int(g["tarih"].nunique()) if len(g) else 0, "islem": int(len(g)),
         "hisse": int(g["hisse"].nunique()) if len(g) else 0}
    if not len(g):
        return {**r, "ort": float("nan"), "gun_gecen": float("nan"), "ort_ilk3siz": float("nan"),
                "stop": float("nan"), "yeterli": False, "gecti": False, "neden": "ölçülmüş işlem yok"}
    gun = _gun_ort(g)
    katki = g.groupby("hisse")["fark"].sum().sort_values(ascending=False)
    kalan = g[~g["hisse"].isin(katki.index[:K["cikarilan_en_iyi_hisse"]])]
    r.update(ort=float(gun.mean()), gun_gecen=float((gun > 0).mean()),
             ort_ilk3siz=float(_gun_ort(kalan).mean()) if len(kalan) else float("nan"),
             stop=float((g["durum"] == "STOP").mean()))
    eksik = [f"{ad} {r[k]}<{K[a]}" for k, a, ad in [("gun", "asgari_gun", "gün"), ("islem", "asgari_islem", "işlem"),
                                                    ("hisse", "asgari_hisse", "hisse")] if r[k] < K[a]]
    r["yeterli"] = not eksik
    sart = []
    if not r["ort"] > 0:
        sart.append("ortalama fark ≤ 0")
    if not r["gun_gecen"] >= K["gun_gecme_orani"]:
        sart.append(f"XU100'ü geçen gün oranı < %{K['gun_gecme_orani'] * 100:.0f}")
    if not r["ort_ilk3siz"] > 0:
        sart.append("en iyi 3 hisse çıkınca fark ≤ 0")
    r["gecti"] = r["yeterli"] and not sart
    r["neden"] = "; ".join((["yetersiz örnek: " + ", ".join(eksik)] if eksik else []) + sart) or "şartları geçti"
    return r


def _kazanan(adaylar: list[str], d: dict, K: dict) -> tuple[str | None, str]:
    if not adaylar:
        return None, ""
    sira = K["basitlik_sirasi"]
    en = max(d[v]["ort"] for v in adaylar)
    grp = [v for v in adaylar if en - d[v]["ort"] < K["beraberlik_fark"]]
    if len(grp) == 1:
        return grp[0], "en yüksek ortalama fark"
    mn = min(d[v]["stop"] for v in grp)
    grp2 = [v for v in grp if d[v]["stop"] - mn <= K["beraberlik_stop"]]
    if len(grp2) == 1:
        return grp2[0], "beraberlik (fark < 1 puan) → düşük stop oranı"
    return sorted(grp2, key=lambda v: sira.index(v) if v in sira else 99)[0], \
        "beraberlik (fark < 1 puan, stop oranı 5 puan içinde) → daha basit olan"


def secim(s: pd.DataFrame, K: dict | None = None) -> tuple[str, dict]:
    """Onaylı kuralı uygular. s: sonuclar() çıktısı. Dönüş: (markdown, özet)."""
    K = K or _kural()
    if s.empty:
        return "Seçim yapılamadı: kayıt yok.", {"kazanan": None}
    s = s[(s["tarih"] >= K["liste_bas"]) & (s["tarih"] <= K["liste_bitis"])]
    acik = int((s["tamam"] == False).sum())  # noqa: E712
    d = {v: _degerlendir(s[s["varyant"] == v], K) for v in K["basitlik_sirasi"] if v in set(s["varyant"])}
    gecen = [v for v in d if d[v]["gecti"]]   # madde 4–5: gölgeler de yarışır (basitlik sırasında en sonda)
    kaz, neden = _kazanan(gecen, d, K)
    golge = {}
    for gv, sv in K["golge_karsilik"].items():
        if gv not in d:
            continue
        if not d[gv]["gecti"]:
            golge[gv] = f"sürekli öğrenme açılmaz ({d[gv]['neden']})"
        elif sv not in d or not d[sv]["gecti"]:
            golge[gv] = "sürekli öğrenme açılır (sabit karşılığı şartları geçemedi)"
        else:
            k2, _ = _kazanan([gv, sv], d, K)
            golge[gv] = "sürekli öğrenme açılır" if k2 == gv else "sürekli öğrenme açılmaz (sabit karşılığı önde ya da berabere)"
    l = [f"## 🏁 VARYANT DENEMESİ — SEÇİM SONUCU (kural: 30.12.2026 onaylı, listeler {K['liste_bas']} – {K['liste_bitis']})", ""]
    if kaz:
        l.append(f"**Kazanan: {AD.get(kaz, kaz)}** — {neden}. Ana liste yapılması Sertan'ın onayıyla olur.")
    else:
        l.append("**Hiçbir varyant şartları geçemedi.** Ana liste (çekirdek · büyüklük-nötr) olduğu gibi devam eder: "
                 "**kanıtlanmadı**. Yeni deneme kararı Sertan'ın.")
    if acik:
        l.append(f"\n_Not: kapsamdaki {acik} işlem henüz 20 iş gününü tamamlamadı, değerlendirmeye alınmadı._")
    l += ["", "| Varyant | Gün | İşlem | Hisse | Ort. fark (gün ağırlıklı) | XU100'ü geçen gün | İlk 3 hisse hariç | Stop oranı | Durum |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v, r in d.items():
        oran = "—" if not np.isfinite(r["gun_gecen"]) else f"%{r['gun_gecen'] * 100:.0f}"
        st = "—" if not np.isfinite(r["stop"]) else f"%{r['stop'] * 100:.0f}"
        l.append(f"| {AD.get(v, v)} | {r['gun']} | {r['islem']} | {r['hisse']} | {_f(r['ort'])} | {oran} | "
                 f"{_f(r['ort_ilk3siz'])} | {st} | {r['neden']} |")
    for gv, m in golge.items():
        l.append(f"\n- {AD.get(gv, gv)}: {m}.")
    ozet = {"kazanan": kaz, "neden": neden, "golge": golge, "acik_islem": acik,
            "varyantlar": {v: {k: (None if isinstance(x, float) and not np.isfinite(x) else x) for k, x in r.items()}
                           for v, r in d.items()}}
    return "\n".join(l), ozet


def secim_karar(fiyat, xu, bugun: str | None = None) -> str:
    """Karar günü ve sonrasında kuralı uygular, sonucu bir kez dosyaya yazar ve raporda gösterir."""
    import json  # noqa: PLC0415
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415
    if not os.path.exists(KURAL) or not os.path.exists(DEFTER) or xu is None or xu.empty:
        return ""
    K = _kural()
    bugun = bugun or datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d")
    if bugun < K["karar"]:
        return ""
    if os.path.exists(SONUC_MD):
        with open(SONUC_MD, encoding="utf-8") as fh:
            return fh.read()
    import bist_karne as KR  # noqa: PLC0415
    eksik = [h for h in pd.read_csv(DEFTER)["hisse"].unique() if h not in fiyat]
    if eksik:
        fiyat = {**fiyat, **KR._indir(eksik)}
    md, ozet = secim(sonuclar(fiyat, xu), K)
    md += f"\n\n_Karar tarihi: {bugun}. Bu sonuç bir kez yazıldı ve sabittir._"
    with open(SONUC_MD, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    with open(SONUC_JSON, "w", encoding="utf-8") as fh:
        json.dump({"tarih": bugun, **ozet}, fh, ensure_ascii=False, indent=1)
    return md


if __name__ == "__main__":
    import bist_karne as KR
    print(karne({}, KR.xu100_indir()))
