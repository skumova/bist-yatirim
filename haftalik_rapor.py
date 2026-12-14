"""
HAFTALIK YATIRIM RAPORU — aylık düzenli yatırım takibi + tarafsız fon karşılaştırması
====================================================================================

Ne yapar (her pazartesi sabahı, GitHub Actions → sana atanmış Issue → e-posta):
  1) TEFAS'taki HİSSE SENEDİ / ENDEKS fonlarının tarafsız ölçütleri: 1/3/6/12 aylık getiri,
     yıllık oynaklık, son 1 yılın en büyük düşüşü, portföy büyüklüğü, yatırımcı sayısı;
     XU100 ile yan yana. Bu bir ÖNERİ listesi değildir; seçim yatırımcınındır.
  2) Yatırımcının KENDİ seçtiği fonlar ve hisseler (data/yatirim_plani.json):
     toplam yatırılan, güncel değer, kâr/zarar, hedef ağırlıktan sapma.
  3) Bu ayın katkısının yatırımcının kendi hedef ağırlıklarına göre aritmetik dağılımı
     (hedefin altında kalan kaleme daha fazla) — kural yatırımcının, hesap sistemin.
  4) Dürüst kıyas: aynı tarihlerde aynı tutarlar XU100'e yatırılsaydı bugün ne olurdu.

Para piyasası fonu ve mevduat bilerek kapsam dışıdır (yatırımcı tercihi).
Bu araç yatırım tavsiyesi vermez.

Plan dosyası (data/yatirim_plani.json) örneği:
{
  "aylik_katki": 50000,
  "hedef": {"FON:XXX": 0.6, "HISSE:THYAO": 0.4},     # yatırımcının seçtiği kalemler/ağırlıklar
  "islemler": [
    {"tarih": "2026-12-15", "kalem": "FON:XXX", "adet": 1234.5, "fiyat": 12.34},
    {"tarih": "2026-12-15", "kalem": "HISSE:THYAO", "adet": 50, "fiyat": 310.0}
  ]
}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

TEFAS = "https://www.tefas.gov.tr"
FIYAT_UC = "/api/funds/fonFiyatBilgiGetir"          # fon başına günlük fiyat (periyod: 1,3,6,12,36,60 ay)
LISTE_UC = "/api/funds/fonGetiriBazliBilgiGetir"    # tüm fonlar + dönem getirileri (tek çağrı)
PLAN = "data/yatirim_plani.json"


# ─────────────────────────────────────────────────────────────────────────────
# VERİ
# ─────────────────────────────────────────────────────────────────────────────
_HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Content-Type": "application/json", "Accept": "application/json, text/plain, */*",
        "Origin": TEFAS, "Referer": TEFAS + "/"}


def _post(uc: str, govde: dict) -> list:
    import requests  # noqa: PLC0415
    for deneme in range(3):
        try:
            r = requests.post(TEFAS + uc, json=govde, headers=_HDR, timeout=25)
            r.raise_for_status()
            return r.json().get("resultList") or []
        except Exception as e:  # noqa: BLE001
            if deneme == 2:
                raise RuntimeError(f"TEFAS {uc}: {e}") from e
            time.sleep(2 * (deneme + 1))
    return []


def fon_listesi() -> pd.DataFrame:
    govde = {"dil": "TR", "fonTipi": "YAT", "kurucuKodu": None, "sfonTurKod": None,
             "fonTurAciklama": None, "islem": 1, "fonTurKod": None, "fonGrubu": None,
             "donemGetiri1a": "1", "donemGetiri3a": "1", "donemGetiri6a": "1", "donemGetiri1y": "1",
             "donemGetiriyb": "1", "donemGetiri3y": "1", "donemGetiri5y": "1",
             "basTarih": None, "bitTarih": None, "calismaTipi": 2, "getiriOrani": "1"}
    return pd.DataFrame(_post(LISTE_UC, govde))


def fon_fiyat(kod: str, periyod: int = 12) -> pd.Series:
    rows = _post(FIYAT_UC, {"fonKodu": kod, "dil": "TR", "periyod": periyod})
    if not rows:
        return pd.Series(dtype=float, name=kod)
    d = pd.DataFrame(rows)
    s = pd.Series(pd.to_numeric(d["fiyat"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(d["tarih"]).dt.normalize(), name=kod)
    return s[~s.index.duplicated()].sort_index().dropna()


def _kol(df: pd.DataFrame, *parcalar: str) -> str | None:
    """Liste yanıtında alan adlarını esnek bul (API alan adları değişebiliyor)."""
    for c in df.columns:
        cl = c.lower()
        if all(p in cl for p in parcalar):
            return c
    return None


def hisse_fonu_mu(unvan: str) -> bool:
    u = unvan.upper().replace("İ", "I")
    # Yatırımcının seçtiği kategori: BIST hisse senedi / endeks fonları (yabancı hisse fonları hariç)
    return ("HISSE" in u) and not any(x in u for x in ("SERBEST", "DEGISKEN", "YABANCI"))


def xu100_ve_hisseler(semboller: list[str], n_bars: int = 400) -> dict[str, pd.Series]:
    from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
    tv = TvDatafeed()
    out = {}
    for s in ["XU100", *semboller]:
        try:
            d = tv.get_hist(s, exchange="BIST", interval=Interval.in_daily, n_bars=n_bars)
            if d is not None and len(d):
                out[s] = d["close"].rename(s)
                out[s].index = pd.to_datetime(out[s].index).normalize()
        except Exception as e:  # noqa: BLE001
            print(f"{s} alınamadı: {e}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FON KARŞILAŞTIRMASI (tarafsız)
# ─────────────────────────────────────────────────────────────────────────────
def _getiri(seri: pd.Series, gun: int) -> float:
    s = seri.dropna()
    if len(s) < 2:
        return np.nan
    hedef = s.index[-1] - timedelta(days=gun)
    once = s[s.index <= hedef]
    if once.empty or (s.index[0] > hedef + timedelta(days=7)):
        return np.nan
    return s.iloc[-1] / once.iloc[-1] - 1


def fon_tablosu(liste: pd.DataFrame, fiyatlar: dict[str, pd.Series]) -> pd.DataFrame:
    """Hisse senedi/endeks fonları: dönem getirileri (TEFAS'ın kendi hesabı) + fiyat serisinden
    oynaklık ve son 12 ayın en büyük düşüşü."""
    k_unvan = _kol(liste, "unvan") or _kol(liste, "fonad")
    k_tur = _kol(liste, "tur", "acik") or _kol(liste, "fontur")
    getiri_kol = {"1ay%": _kol(liste, "1a"), "3ay%": _kol(liste, "3a"), "6ay%": _kol(liste, "6a"),
                  "12ay%": _kol(liste, "1y")}
    satir = []
    for _, r in liste.iterrows():
        kod = r.get("fonKodu")
        s = fiyatlar.get(kod, pd.Series(dtype=float))
        ret = s.pct_change().dropna()
        dd = (s / s.cummax() - 1).min() if len(s) > 20 else np.nan
        d = {"kod": kod, "unvan": str(r.get(k_unvan, ""))[:48],
             "tur": str(r.get(k_tur, "")) if k_tur else "",
             "oynaklik%": ret.std() * np.sqrt(250) * 100 if len(ret) > 20 else np.nan,
             "maxDD12%": dd * 100 if np.isfinite(dd) else np.nan}
        for ad, k in getiri_kol.items():
            v = pd.to_numeric(r.get(k), errors="coerce") if k else np.nan
            if not np.isfinite(v) and len(s):  # alan yoksa fiyattan hesapla
                v = _getiri(s, {"1ay%": 30, "3ay%": 91, "6ay%": 182, "12ay%": 365}[ad]) * 100
            d[ad] = v
        satir.append(d)
    return pd.DataFrame(satir)


def hisse_fonlari(liste: pd.DataFrame) -> list[str]:
    k_unvan = _kol(liste, "unvan") or _kol(liste, "fonad")
    k_tur = _kol(liste, "tur", "acik") or _kol(liste, "fontur")
    kodlar = []
    for _, r in liste.iterrows():
        metin = f"{r.get(k_unvan, '')} {r.get(k_tur, '') if k_tur else ''}"
        if hisse_fonu_mu(metin):
            kodlar.append(r["fonKodu"])
    return kodlar


# ─────────────────────────────────────────────────────────────────────────────
# PORTFÖY TAKİBİ
# ─────────────────────────────────────────────────────────────────────────────
def plan_oku(yol: str = PLAN) -> dict:
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as fh:
            return json.load(fh)
    return {"aylik_katki": 50000, "hedef": {}, "islemler": []}


def fiyat_serisi(kalem: str, fon_fiyat: pd.DataFrame, hisse: dict[str, pd.Series]) -> pd.Series:
    tur, kod = kalem.split(":", 1)
    if tur == "FON":
        return fon_fiyat[kod].dropna() if kod in fon_fiyat else pd.Series(dtype=float)
    return hisse.get(kod, pd.Series(dtype=float)).dropna()


def portfoy_durumu(plan: dict, fon_fiyat: pd.DataFrame, hisse: dict[str, pd.Series]) -> dict:
    isl = pd.DataFrame(plan.get("islemler", []))
    if isl.empty:
        return {"bos": True}
    isl["tarih"] = pd.to_datetime(isl["tarih"])
    isl["tutar"] = isl["adet"] * isl["fiyat"]
    satir = []
    for kalem, g in isl.groupby("kalem"):
        s = fiyat_serisi(kalem, fon_fiyat, hisse)
        son = float(s.iloc[-1]) if len(s) else np.nan
        adet, maliyet = g["adet"].sum(), g["tutar"].sum()
        satir.append({"kalem": kalem, "adet": adet, "maliyet": maliyet, "son_fiyat": son,
                      "deger": adet * son, "kz%": (adet * son / maliyet - 1) * 100})
    t = pd.DataFrame(satir)
    toplam_yatirim, toplam_deger = t["maliyet"].sum(), t["deger"].sum()
    t["agirlik%"] = t["deger"] / toplam_deger * 100
    hedef = plan.get("hedef", {})
    t["hedef%"] = t["kalem"].map(lambda k: hedef.get(k, 0) * 100)
    # XU100 kıyası: aynı günler, aynı tutarlar
    xu = hisse.get("XU100", pd.Series(dtype=float)).dropna()
    xu_deger = np.nan
    if len(xu):
        pay = 0.0
        for _, r in isl.iterrows():
            o = xu[xu.index <= r["tarih"]]
            if len(o):
                pay += r["tutar"] / o.iloc[-1]
        xu_deger = pay * xu.iloc[-1]
    return {"bos": False, "tablo": t, "yatirim": toplam_yatirim, "deger": toplam_deger,
            "xu100_deger": xu_deger, "ilk": isl["tarih"].min()}


def bu_ay_dagilim(plan: dict, durum: dict) -> pd.DataFrame:
    """Yatırımcının HEDEF ağırlıklarına göre bu ayın katkısını böl: önce hedefin altında kalanlar."""
    hedef = plan.get("hedef", {})
    katki = float(plan.get("aylik_katki", 0))
    if not hedef or katki <= 0:
        return pd.DataFrame()
    mevcut = {}
    if not durum.get("bos"):
        mevcut = dict(zip(durum["tablo"]["kalem"], durum["tablo"]["deger"].fillna(0)))
    yeni_toplam = sum(mevcut.values()) + katki
    eksik = {k: max(w * yeni_toplam - mevcut.get(k, 0), 0) for k, w in hedef.items()}
    top = sum(eksik.values())
    pay = {k: (v / top * katki if top > 0 else hedef[k] * katki) for k, v in eksik.items()}
    return pd.DataFrame({"kalem": list(pay), "tutar_TL": [round(v, -1) for v in pay.values()],
                         "hedef%": [hedef[k] * 100 for k in pay]})


# ─────────────────────────────────────────────────────────────────────────────
# RAPOR
# ─────────────────────────────────────────────────────────────────────────────
def _f(x, d=1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _md_tablo(df: pd.DataFrame, kol: list[str], basliklar: list[str], ond: dict | None = None) -> str:
    ond = ond or {}
    l = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    for _, r in df.iterrows():
        h = []
        for k in kol:
            v = r[k]
            h.append(_f(v, ond.get(k, 1)) if isinstance(v, (int, float, np.floating)) else str(v))
        l.append("| " + " | ".join(h) + " |")
    return "\n".join(l)


def rapor(fon: pd.DataFrame, xu: pd.Series | None, plan: dict, durum: dict, veri_tarihi) -> str:
    veri_tarihi = pd.Timestamp(veri_tarihi)
    l = [f"## 📊 Haftalık yatırım raporu — {datetime.now(timezone(timedelta(hours=3))):%d.%m.%Y}",
         f"Veri: TEFAS {veri_tarihi:%d.%m.%Y} · aylık katkı planı {_f(plan.get('aylik_katki', 0), 0)} TL", ""]
    # Kısa özet (telefonda ilk ekranda görünsün)
    oz = ["**Özet**"]
    if xu is not None and len(xu):
        oz.append(f"- XU100: 1 hafta %{_f(_getiri(xu, 7) * 100)} · 1 ay %{_f(_getiri(xu, 30) * 100)} · "
                  f"12 ay %{_f(_getiri(xu, 365) * 100)}")
    if durum.get("bos"):
        oz.append("- Portföy: henüz işlem kaydı yok (fon/hisse seçimini ve alımları yazınca takip başlar)")
    else:
        oz.append(f"- Portföy: {_f(durum['deger'], 0)} TL (yatırılan {_f(durum['yatirim'], 0)} TL, "
                  f"%{_f((durum['deger'] / durum['yatirim'] - 1) * 100)})")
    if len(fon):
        endeks = fon[fon["unvan"].str.upper().str.contains("ENDEKS")]
        if len(endeks):
            oz.append(f"- BIST endeks fonları 12 ay medyan getiri: %{_f(endeks['12ay%'].median())} "
                      f"({len(endeks)} fon)")
    l += oz + [""]
    # 1) Portföy
    l.append("### 1) Senin portföyün")
    if durum.get("bos"):
        l.append("Henüz işlem kaydı yok. Aşağıdaki tablolara bakıp seçtiğin fonları/hisseleri ve "
                 "aldığın adet/fiyatı yaz; sisteme işlenecek.")
    else:
        t = durum["tablo"]
        l.append(_md_tablo(t, ["kalem", "maliyet", "deger", "kz%", "agirlik%", "hedef%"],
                           ["Kalem", "Yatırılan TL", "Değer TL", "K/Z %", "Ağırlık %", "Hedef %"],
                           {"maliyet": 0, "deger": 0}))
        kz = durum["deger"] / durum["yatirim"] - 1
        l.append(f"\n**Toplam:** yatırılan {_f(durum['yatirim'], 0)} TL → değer {_f(durum['deger'], 0)} TL "
                 f"(%{_f(kz * 100)})")
        if np.isfinite(durum["xu100_deger"]):
            fark = durum["deger"] - durum["xu100_deger"]
            l.append(f"**Aynı tutarlar aynı günlerde XU100'e girseydi:** {_f(durum['xu100_deger'], 0)} TL → "
                     f"seçimlerin endekse göre **{'+' if fark >= 0 else ''}{_f(fark, 0)} TL**")
    # 2) Bu ayın dağılımı
    d = bu_ay_dagilim(plan, durum)
    l.append("\n### 2) Bu ayın katkısı (senin hedef ağırlıklarına göre)")
    l.append(_md_tablo(d, ["kalem", "tutar_TL", "hedef%"], ["Kalem", "Tutar TL", "Hedef %"], {"tutar_TL": 0})
             if not d.empty else "Hedef ağırlık tanımlanmadı — fon/hisse seçimini yazınca hesaplanır.")
    # 3) Fon karşılaştırması
    l.append(f"\n### 3) Hisse senedi / endeks fonları — tarafsız karşılaştırma ({len(fon)} fon)")
    if xu is not None and len(xu):
        l.append(f"Kıyas **XU100**: 1 ay %{_f(_getiri(xu, 30) * 100)} · 3 ay %{_f(_getiri(xu, 91) * 100)} · "
                 f"6 ay %{_f(_getiri(xu, 182) * 100)} · 12 ay %{_f(_getiri(xu, 365) * 100)}")
    kol = ["kod", "unvan", "1ay%", "3ay%", "6ay%", "12ay%", "oynaklik%", "maxDD12%"]
    bas = ["Kod", "Fon", "1A %", "3A %", "6A %", "12A %", "Oyn. %", "MaxDD12 %"]
    endeks = fon[fon["unvan"].str.upper().str.contains("ENDEKS")].sort_values("12ay%", ascending=False)
    if len(endeks):
        l.append(f"\n**Endeks fonları ({len(endeks)}):**\n" + _md_tablo(endeks.head(15), kol, bas))
    yil = fon.dropna(subset=["12ay%"]).sort_values("12ay%", ascending=False).head(15)
    l.append("\n**12 aylık getiriye göre ilk 15 hisse senedi fonu:**\n" + _md_tablo(yil, kol, bas))
    risk = fon.dropna(subset=["12ay%", "maxDD12%"]).sort_values("maxDD12%", ascending=False).head(10)
    l.append("\n**Son 12 ayda en az düşen 10 fon (MaxDD'ye göre):**\n" + _md_tablo(risk, kol, bas))
    if xu is not None and len(xu):
        x12 = _getiri(xu, 365) * 100
        oran = (fon["12ay%"] > x12).mean() * 100
        l.append(f"\n12 ayda XU100'ü geçen fon oranı: **%{_f(oran, 0)}** ({fon['12ay%'].notna().sum()} fon içinde).")
    l += ["", "_Bu rapor bilgi amaçlıdır, yatırım tavsiyesi değildir. Geçmiş getiri gelecek getirinin "
          "göstergesi değildir. Sıralamalar yalnız ölçüte göre dizilmiştir; seçim yatırımcıya aittir._"]
    return "\n".join(l)


def main() -> None:
    ap = argparse.ArgumentParser(description="Haftalık yatırım raporu")
    ap.add_argument("--rapor", default="rapor_haftalik.md")
    ap.add_argument("--plan", default=PLAN)
    ap.add_argument("--test-tefas", action="store_true", help="yalnız TEFAS erişimini dene")
    a = ap.parse_args()
    if a.test_tefas:
        liste = fon_listesi()
        print(f"TEFAS liste OK: {len(liste)} fon · alanlar: {list(liste.columns)}")
        print(liste.head(3).to_string())
        kod = liste["fonKodu"].iloc[0]
        print(f"fiyat örneği {kod}:", fon_fiyat(kod, 1).tail(3).to_dict())
        return
    plan = plan_oku(a.plan)
    print("TEFAS fon listesi indiriliyor...")
    liste = fon_listesi()
    kodlar = hisse_fonlari(liste)
    plan_fon = [k.split(":", 1)[1] for k in list(plan.get("hedef", {})) + [i["kalem"] for i in plan.get("islemler", [])]
                if k.startswith("FON:")]
    print(f"{len(liste)} fon, {len(kodlar)} hisse senedi/endeks fonu")
    # Ayrıntılı fiyat serisi (oynaklık/MaxDD) yalnız raporda görünecek fonlar için: endeks fonları,
    # TEFAS 12A getirisine göre ilk 30, yatırımcının kendi fonları. Paralel ve sınırlı.
    hl = liste[liste["fonKodu"].isin(kodlar)].copy()
    k1y = _kol(hl, "1y")
    k_unvan = _kol(hl, "unvan") or _kol(hl, "fonad")
    secim = set(plan_fon)
    if k1y:
        hl["_1y"] = pd.to_numeric(hl[k1y], errors="coerce")
        secim |= set(hl.sort_values("_1y", ascending=False)["fonKodu"].head(30))
    if k_unvan:
        secim |= set(hl[hl[k_unvan].astype(str).str.upper().str.contains("ENDEKS")]["fonKodu"].head(25))
    if not k1y:
        secim |= set(kodlar[:60])
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    fiyatlar = {}
    def _al(kod):
        try:
            return kod, fon_fiyat(kod, 12)
        except Exception as e:  # noqa: BLE001
            print(f"  {kod}: {e}")
            return kod, None
    with ThreadPoolExecutor(max_workers=6) as ex:
        for kod, s_ in ex.map(_al, sorted(secim)):
            if s_ is not None and len(s_):
                fiyatlar[kod] = s_
    print(f"{len(fiyatlar)} fonun fiyat serisi alındı")
    fon = fon_tablosu(liste[liste["fonKodu"].isin(kodlar)], fiyatlar)
    fon_fiyat_df = pd.DataFrame(fiyatlar).sort_index()
    veri_tarihi = fon_fiyat_df.index.max()
    hisseler = sorted({k.split(":", 1)[1] for k in list(plan.get("hedef", {}))
                       + [i["kalem"] for i in plan.get("islemler", [])] if k.startswith("HISSE:")})
    px = xu100_ve_hisseler(hisseler)
    durum = portfoy_durumu(plan, fon_fiyat_df, px)
    md = rapor(fon, px.get("XU100"), plan, durum, veri_tarihi)
    print(md)
    with open(a.rapor, "w", encoding="utf-8") as fh:
        fh.write(md)


if __name__ == "__main__":
    main()
