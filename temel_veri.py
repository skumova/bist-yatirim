"""
TEMEL VERİ TOPLAYICI — İş Yatırım mali tabloları (çeyreklik) + günlük piyasa değeri, sektör eşlemesi
====================================================================================================
Kaynaklar
  * MaliTablo  : https://www.isyatirim.com.tr/.../Data.aspx/MaliTablo  (XI_29; banka UFRS_K; yoksa UFRS)
  * HisseTekil : günlük kapanış, PD (piyasa değeri), HAO_PD (halka açık PD), SERMAYE, dolar bazlı fiyat
  * TradingView tarayıcısı: sektör / alt sektör (durağan bilgi; geçmişe uygulanabilir)

Önbellek (depoya işlenir, artımlı):
  data/temel/mali/<KOD>.csv.gz    satır = kalem, sütun = çeyrek (YYYY/MM), + grup bilgisi
  data/temel/gunluk/<KOD>.csv.gz  günlük PD/HAO_PD/SERMAYE/dolar fiyat
  data/temel/sektor.csv           kod, sektör, alt sektör
  data/temel/durum.json           hangi hisse hangi yıla kadar çekildi

İleri-bakış koruması (kullanım tarafında, temel_ozellik.py): bir çeyreğin verisi ancak
açıklanma gecikmesinden SONRA kullanılabilir (Q1–Q3: dönem sonu + 75 gün, Q4: + 100 gün).

Kullanım:
  python temel_veri.py --topla --sure-dk 300 --is-parcacigi 4   # kaldığı yerden devam eder
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime

import pandas as pd
import requests

KLASOR = "data/temel"
MALI = f"{KLASOR}/mali"
GUNLUK = f"{KLASOR}/gunluk"
DURUM = f"{KLASOR}/durum.json"
SEKTOR = f"{KLASOR}/sektor.csv"
URL_MALI = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"
URL_GUN = "https://www.isyatirim.com.tr/_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseTekil"
UA = {"User-Agent": "Mozilla/5.0 (bist-yatirim temel veri toplayici)"}
ILK_YIL = 2021
_kilit = threading.Lock()


def _get(url: str, params: dict | None = None, timeout: int = 60, deneme: int = 3):
    for i in range(deneme):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            if i == deneme - 1:
                raise
            time.sleep(3 * (i + 1))
    return None


def mali_yil(kod: str, grup: str, yil: int) -> pd.DataFrame:
    p = {"companyCode": kod, "exchange": "TRY", "financialGroup": grup,
         "year1": yil, "period1": 3, "year2": yil, "period2": 6, "year3": yil, "period3": 9,
         "year4": yil, "period4": 12}
    v = (_get(URL_MALI, p) or {}).get("value") or []
    if not v:
        return pd.DataFrame()
    d = pd.DataFrame(v).set_index("itemCode")
    d = d.rename(columns={f"value{i}": f"{yil}/{m:02d}" for i, m in zip(range(1, 5), (3, 6, 9, 12))})
    return d[["itemDescTr"] + [c for c in d.columns if c.startswith(str(yil))]]


def mali_hisse(kod: str, son_yil: int, mevcut: pd.DataFrame | None, gruplar: list[str]) -> tuple[pd.DataFrame, str]:
    """Bir hissenin eksik yıllarını çek; doğru grubu ilk dolu yanıttan öğren."""
    grup_bilinen = None if mevcut is None or mevcut.empty else mevcut.attrs.get("grup")
    adaylar = [grup_bilinen] if grup_bilinen else gruplar
    for g in adaylar:
        parcalar = [] if mevcut is None else [mevcut]
        basla = ILK_YIL
        if mevcut is not None and not mevcut.empty:
            dolu = [c for c in mevcut.columns if c[:4].isdigit() and pd.to_numeric(mevcut[c], errors="coerce").abs().sum() > 0]
            basla = int(max(dolu)[:4]) if dolu else ILK_YIL      # son dolu yılı yeniden çek (yeni çeyrek)
        bulundu = False
        for y in range(basla, son_yil + 1):
            d = mali_yil(kod, g, y)
            if not d.empty:
                bulundu = True
                parcalar.append(d)
        if bulundu:
            birlesik = pd.concat(parcalar, axis=1)
            birlesik = birlesik.loc[:, ~birlesik.columns.duplicated(keep="last")]
            aciklama = birlesik["itemDescTr"].iloc[:, -1] if isinstance(birlesik["itemDescTr"], pd.DataFrame) else birlesik["itemDescTr"]
            birlesik = birlesik.drop(columns="itemDescTr")
            birlesik.insert(0, "itemDescTr", aciklama)
            return birlesik, g
    return pd.DataFrame(), ""


def gunluk_hisse(kod: str, bas: str) -> pd.DataFrame:
    p = {"hisse": kod, "startdate": bas, "enddate": date.today().strftime("%d-%m-%Y")}
    v = (_get(URL_GUN, p) or {}).get("value") or []
    if not v:
        return pd.DataFrame()
    d = pd.DataFrame(v)
    d["tarih"] = pd.to_datetime(d["HGDG_TARIH"], dayfirst=True, errors="coerce")
    keep = ["tarih", "HGDG_KAPANIS", "PD", "HAO_PD", "SERMAYE", "DOLAR_BAZLI_FIYAT", "HG_HACIM"]
    return d[[c for c in keep if c in d.columns]].dropna(subset=["tarih"])


def sektorler() -> pd.DataFrame:
    govde = {"markets": ["turkey"], "columns": ["name", "sector", "industry"], "range": [0, 2000],
             "filter": [{"left": "type", "operation": "equal", "right": "stock"},
                        {"left": "exchange", "operation": "equal", "right": "BIST"}]}
    req = urllib.request.Request("https://scanner.tradingview.com/turkey/scan", data=json.dumps(govde).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    r = json.loads(urllib.request.urlopen(req, timeout=30).read())
    return pd.DataFrame([dict(zip(["kod", "sektor", "alt_sektor"], x["d"])) for x in r["data"]])


def _oku(yol: str) -> pd.DataFrame | None:
    if not os.path.exists(yol):
        return None
    d = pd.read_csv(yol, index_col=0)
    grup = d.columns[0] if d.columns[0].startswith("GRUP:") else None
    if grup:
        d.attrs["grup"] = grup.split(":", 1)[1]
        d = d.drop(columns=grup)
    return d


def topla(sure_dk: int, is_parcacigi: int) -> None:
    os.makedirs(MALI, exist_ok=True)
    os.makedirs(GUNLUK, exist_ok=True)
    sek = sektorler()
    sek.to_csv(SEKTOR, index=False)
    kodlar = sorted(sek["kod"].unique())
    durum = json.load(open(DURUM)) if os.path.exists(DURUM) else {}
    bugun = date.today()
    son_yil = bugun.year
    bitis = time.time() + sure_dk * 60
    # Öncelik: hiç çekilmemiş → en eski güncellenen
    kodlar.sort(key=lambda k: durum.get(k, {}).get("guncel", "0000"))

    def is_(kod: str) -> str:
        if time.time() > bitis:
            return f"{kod}: süre doldu"
        yol_m = f"{MALI}/{kod}.csv.gz"
        mevcut = _oku(yol_m)
        sek_k = sek.loc[sek["kod"] == kod, "sektor"].iloc[0] if (sek["kod"] == kod).any() else ""
        gruplar = ["UFRS_K", "XI_29", "UFRS"] if sek_k == "Finance" else ["XI_29", "UFRS_K", "UFRS"]
        try:
            m, g = mali_hisse(kod, son_yil, mevcut, gruplar)
            if not m.empty:
                m.insert(0, f"GRUP:{g}", "")
                m.to_csv(yol_m)
            yol_g = f"{GUNLUK}/{kod}.csv.gz"
            eski = pd.read_csv(yol_g, parse_dates=["tarih"]) if os.path.exists(yol_g) else pd.DataFrame()
            bas = (eski["tarih"].max() - pd.Timedelta(days=5)).strftime("%d-%m-%Y") if len(eski) else f"01-01-{ILK_YIL}"
            gn = gunluk_hisse(kod, bas)
            if len(gn):
                tum = pd.concat([eski, gn]).drop_duplicates("tarih", keep="last").sort_values("tarih")
                tum.to_csv(yol_g, index=False)
            with _kilit:
                durum[kod] = {"guncel": bugun.isoformat(), "grup": g, "ceyrek": int(m.shape[1] - 2) if not m.empty else 0}
            return f"{kod}: {g or 'mali yok'} · {m.shape[1] - 2 if not m.empty else 0} çeyrek · {len(gn)} gün"
        except Exception as e:  # noqa: BLE001
            return f"{kod}: HATA {e}"

    bitti = 0
    with ThreadPoolExecutor(max_workers=is_parcacigi) as ex:
        for f in as_completed([ex.submit(is_, k) for k in kodlar]):
            bitti += 1
            sonuc = f.result()
            if bitti % 10 == 0 or "HATA" in sonuc:
                print(f"[{bitti}/{len(kodlar)}] {sonuc}", flush=True)
            if bitti % 50 == 0:
                with _kilit:
                    json.dump(durum, open(DURUM, "w"), indent=0)
    json.dump(durum, open(DURUM, "w"), indent=0)
    guncel = sum(1 for k in kodlar if durum.get(k, {}).get("guncel") == bugun.isoformat())
    print(f"\nBitti: {guncel}/{len(kodlar)} hisse bugün güncellendi · {datetime.now():%H:%M}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topla", action="store_true")
    ap.add_argument("--sure-dk", type=int, default=300)
    ap.add_argument("--is-parcacigi", type=int, default=4)
    a = ap.parse_args()
    if a.topla:
        topla(a.sure_dk, a.is_parcacigi)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
