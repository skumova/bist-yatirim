"""OLAY-KAP-v1 — KAP kurumsal olaylarının (bedelsiz, geri alım, kâr payı) piyasa yönünden bağımsız getirisi.
python olay_kap.py --topla     # KAP bildirimlerini indir → data/olay/kap_ham.csv (önbellek, artımlı)
python olay_kap.py --test      # olay çalışması → data/olay/olay_kap_rapor.md
python olay_kap.py --selftest  # sentetik öz test
python olay_kap.py --tani      # KAP erişim tanısı: tek istek, HTTP kodu + ilk 200 karakter"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import unicodedata

import numpy as np
import pandas as pd

SP_YOL = "spec_olay_kap.json"
SP = json.load(open(SP_YOL, encoding="utf-8")); SP_HASH = hashlib.sha256(open(SP_YOL, "rb").read()).hexdigest()[:12]
KLASOR = "data/olay"; HAM = f"{KLASOR}/kap_ham.csv"; RAPOR = f"{KLASOR}/olay_kap_rapor.md"
BAS, BIT = (pd.Timestamp(x) for x in SP["donem"])
ANAHTAR = ("sermaye artirim", "geri al", "kar payi")


def sade(x: str) -> str:
    x = str(x).replace("İ", "i").replace("I", "ı").lower()
    x = x.translate(str.maketrans("ıâîûçğöş", "iaiucgos"))
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode()


# ─────────────────────────────── erişim tanısı
TANI = "data/durum/kap_tani.txt"
TAMAM = f"{KLASOR}/kap_ham.tamam"          # yerelde eksiksiz indirilince yazılır → GitHub toplamayı atlar


def tani() -> bool:
    """KAP şirket listesine TEK istek: HTTP kodu + yanıtın ilk 200 karakteri. Engel dolanmaz."""
    import httpx  # noqa: PLC0415
    from kap_client._client import _DEFAULT_HEADERS  # noqa: PLC0415
    from kap_client._endpoints import COMPANY_ITEMS_URL  # noqa: PLC0415
    url = f"{COMPANY_ITEMS_URL}/HT/A"
    try:
        r = httpx.get(url, headers=_DEFAULT_HEADERS, timeout=30, follow_redirects=True)
        govde = r.text[:200].replace("\n", " ")
        try:
            n = len(r.json()) if r.status_code == 200 else 0
        except Exception:  # noqa: BLE001
            n = 0
        satir = f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%M}Z GET {url} → HTTP {r.status_code} · {r.headers.get('content-type', '?')} · {n} kayıt · ilk 200: {govde}"
        ok = r.status_code == 200 and n > 0
    except Exception as e:  # noqa: BLE001
        satir, ok = f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%M}Z GET {url} → istek hatası: {type(e).__name__}: {e}", False
    print(satir, flush=True)
    os.makedirs(os.path.dirname(TANI), exist_ok=True)
    open(TANI, "a", encoding="utf-8").write(satir + "\n")
    if not ok:
        tani_alternatif()
    return ok


def tani_alternatif() -> None:
    """Şirket listesi uç noktası boşsa iki alternatif yolu TEK'er istekle yoklar (engel dolanmaz, yalnız ölçer)."""
    import re  # noqa: PLC0415
    import httpx  # noqa: PLC0415
    from kap_client._client import _DEFAULT_HEADERS  # noqa: PLC0415
    from kap_client._endpoints import BASE_URL, MEMBER_DISCLOSURE_QUERY_URL  # noqa: PLC0415
    satirlar = []
    # a) Bildirim sorgusu: şirket listesi BOŞ, son 7 gün → tüm şirketler dönüyor mu?
    bit = pd.Timestamp.now().normalize(); bas = bit - pd.Timedelta(days=7)
    govde = {"fromDate": f"{bas:%Y-%m-%d}", "toDate": f"{bit:%Y-%m-%d}", "mkkMemberOidList": [], "disclosureClass": "", "subjectList": []}
    try:
        r = httpx.post(MEMBER_DISCLOSURE_QUERY_URL, json=govde, headers=_DEFAULT_HEADERS, timeout=60)
        try:
            j = r.json(); rows = j if isinstance(j, list) else (j.get("data") or j.get("content") or [])
        except Exception:  # noqa: BLE001
            rows = []
        kodlar = {str(x.get("stockCodes") or x.get("stockCode") or "") for x in rows if isinstance(x, dict)} - {""}
        konular = sorted({str(x.get("subject", ""))[:40] for x in rows if isinstance(x, dict)})[:6]
        satirlar.append(f"  a) POST byCriteria (boş şirket listesi, 7 gün) → HTTP {r.status_code} · {len(rows)} bildirim · {len(kodlar)} farklı hisse kodu · "
                        f"anahtarlar: {sorted(rows[0].keys())[:12] if rows and isinstance(rows[0], dict) else '-'} · konu örnekleri: {konular} · ilk 200: {r.text[:200]!r}")
    except Exception as e:  # noqa: BLE001
        satirlar.append(f"  a) POST byCriteria → istek hatası: {type(e).__name__}: {e}")
    # b) BIST şirketler sayfası: şirket kimlikleri (32 hane hex) sayfada var mı?
    try:
        r = httpx.get(f"{BASE_URL}/tr/bist-sirketler", headers=_DEFAULT_HEADERS, timeout=60, follow_redirects=True)
        oid = set(re.findall(r"[0-9a-f]{32}", r.text)); oz = set(re.findall(r"sirket-bilgileri/ozet/([0-9a-f]{32})", r.text))
        kod = re.findall(r'\\?"stockCode\\?"\s*:\s*\\?"([A-Z0-9, ]{3,30})', r.text)
        satirlar.append(f"  b) GET /tr/bist-sirketler → HTTP {r.status_code} · {len(r.text):,} karakter · {len(oid)} hex kimlik · {len(oz)} özet bağlantısı · "
                        f"{len(kod)} stockCode alanı · örnek: {list(oz)[:2]} {kod[:3]}")
    except Exception as e:  # noqa: BLE001
        satirlar.append(f"  b) GET /tr/bist-sirketler → istek hatası: {type(e).__name__}: {e}")
    for x in satirlar:
        print(x, flush=True)
    open(TANI, "a", encoding="utf-8").write("\n".join(satirlar) + "\n")


# ─────────────────────────────── toplama
# 23.12.2026: KAP'ın şirket listesi uç noktası (/tr/api/company/items/*/A) HERKESE boş dönüyor (GitHub'dan ve
# Türkiye'den aynı) → kap-client fetch_companies() 0 şirket veriyor. Bunun yerine bildirim sorgusu şirket listesi
# VERİLMEDEN, gün gün çağrılıyor: tüm şirketlerin bildirimleri gelir. Sorgu başına 2.000 kayıt tavanı var; bir gün
# tavana değerse o gün özel durum açıklamaları (ODA) ile daraltılır ve kayda uyarı düşülür.
GUNLER = f"{KLASOR}/kap_gunler.txt"     # tamamlanan günler (kaldığı yerden devam)
TAVAN = 2000


def _gun_sorgu(http, gun: str, sinif: str = "") -> list:
    from kap_client._endpoints import MEMBER_DISCLOSURE_QUERY_URL, MemberDisclosureQueryBody  # noqa: PLC0415
    govde = MemberDisclosureQueryBody(fromDate=gun, toDate=gun, mkkMemberOidList=[], disclosureClass=sinif, subjectList=[])
    return http.post(MEMBER_DISCLOSURE_QUERY_URL, govde)


def satir_donustur(rows: list) -> list[dict]:
    from kap_client._endpoints import DisclosureRow  # noqa: PLC0415
    from kap_client._models import Disclosure  # noqa: PLC0415
    out = []
    for raw in rows:
        try:
            d = Disclosure.from_row(DisclosureRow.model_validate(raw))
        except Exception:  # noqa: BLE001
            continue
        if not d.stock_codes or not any(w in sade(f"{d.subject} {d.summary}") for w in ANAHTAR):
            continue                                   # depo küçük kalsın: yalnız ilgili ve hisse kodlu bildirimler
        out.append({"hisse": d.stock_codes.split(",")[0].strip(), "yil": d.publish_datetime.year, "zaman": d.publish_datetime.isoformat(),
                    "konu": d.subject, "ozet": d.summary[:400], "tip": d.disclosure_type, "index": d.index})
    return out


def topla(deneme: bool = False) -> None:
    global HAM, GUNLER, TAMAM  # noqa: PLW0603
    if deneme:                                         # duman testi: depoya yazılmaz
        HAM, GUNLER, TAMAM = "/tmp/kap_deneme.csv", "/tmp/kap_deneme_gun.txt", "/tmp/kap_deneme.tamam"
    from kap_client._client import KapHttpClient  # noqa: PLC0415
    os.makedirs(KLASOR, exist_ok=True)
    bitti = set(open(GUNLER).read().split()) if os.path.exists(GUNLER) else set()
    gunler = [d.strftime("%Y-%m-%d") for d in pd.date_range(BAS, BIT, freq="D") if d.strftime("%Y-%m-%d") not in bitti]
    if deneme:                                         # duman testi: 5 gün, depoya yazılmaz
        HAM, GUNLER, TAMAM = "/tmp/kap_deneme.csv", "/tmp/kap_deneme_gun.txt", "/tmp/kap_deneme.tamam"
        gunler = ["2024-03-04", "2024-04-30", "2024-05-10", "2025-06-02", "2026-03-31"]
    print(f"KAP: {len(gunler)} gün sorgulanacak (tamamlanmış {len(bitti)})", flush=True)
    toplam = uyari = 0
    with KapHttpClient() as http:
        for i, gun in enumerate(gunler, 1):
            try:
                rows = _gun_sorgu(http, gun)
                if len(rows) >= TAVAN:
                    rows = _gun_sorgu(http, gun, "ODA"); uyari += 1
                    print(f"  {gun}: tavan ({TAVAN}) → yalnız ODA ile {len(rows)} kayıt{' — ODA da tavanda!' if len(rows) >= TAVAN else ''}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {gun}: {e}", flush=True); time.sleep(5); continue
            sat = satir_donustur(rows); toplam += len(sat)
            if sat:
                pd.DataFrame(sat).to_csv(HAM, mode="a", header=not os.path.exists(HAM), index=False)
            open(GUNLER, "a").write(gun + "\n")
            if i % 30 == 0:
                print(f"  {i}/{len(gunler)} gün · {toplam} ilgili bildirim", flush=True)
                open(f"{KLASOR}/kap_ilerleme.log", "a").write(f"{pd.Timestamp.now('UTC'):%H:%M:%S} {i}/{len(gunler)} gün · {toplam} ilgili · tavan uyarısı {uyari}\n")
    if not os.path.exists(HAM):
        tani()
        raise SystemExit("⛔ Hiç ilgili bildirim kaydedilemedi (data/olay/kap_ham.csv oluşmadı). Ayrıntı: data/durum/kap_tani.txt")
    d = pd.read_csv(HAM).drop_duplicates(["index"])
    d.to_csv(HAM, index=False); print("toplam ilgili bildirim:", len(d), "· tavan uyarısı:", uyari)
    if deneme:
        R = olaylari_cikar(d)
        satir = (f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%M}Z DUMAN TESTİ (5 gün): {len(d)} ilgili bildirim · {d.hisse.nunique()} hisse · "
                 f"olaylar {R.tur.value_counts().to_dict() if len(R) else {}} · tavan uyarısı {uyari} · örnek konular {sorted(d.konu.unique())[:4]}")
        print(satir); os.makedirs(os.path.dirname(TANI), exist_ok=True); open(TANI, "a", encoding="utf-8").write(satir + "\n")
        return
    open(TAMAM, "w").write(f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%M}Z · {d.hisse.nunique()} şirket · {len(d)} ilgili bildirim · tavan uyarısı {uyari}\n")


# ─────────────────────────────── olay tanımları
def olaylari_cikar(H: pd.DataFrame) -> pd.DataFrame:
    H = H[H["index"] >= 0].drop_duplicates("index").copy()
    H["t"] = pd.to_datetime(H["zaman"], errors="coerce"); H = H.dropna(subset=["t"])
    H["k"] = H["konu"].map(sade); H["m"] = (H["konu"].fillna("") + " " + H["ozet"].fillna("")).map(sade)
    maske = {
        "BEDELSIZ": H.k.str.contains("sermaye artirim") & H.m.str.contains("bedelsiz"),
        # KAP'ın yeni formu ("Payların Geri Alınmasına İlişkin Bildirim") hem program kararını hem işlemi taşır:
        # program = karar/başlatma/onay dili geçen; geri kalanı işlem sayılır.
        "GERI_ALIM_PROGRAMI": H.m.str.contains("geri al") & H.m.str.contains("program") & H.m.str.contains("baslat|onay|karar"),
        "GERI_ALIM_ISLEMI": (H.k.str.contains("geri alinan pay") | H.k.str.contains("paylarin geri alinmasi"))
                            & ~(H.m.str.contains("program") & H.m.str.contains("baslat|onay|karar")),
        "KAR_PAYI": H.k.str.contains("kar payi dagitim"),
    }
    bosluk = {"BEDELSIZ": 120, "GERI_ALIM_PROGRAMI": 180, "GERI_ALIM_ISLEMI": 30, "KAR_PAYI": 300}
    R = []
    for tur, m in maske.items():
        for hisse, g in H[m].sort_values("t").groupby("hisse"):
            son = None
            for t in g["t"]:
                if son is None or (t - son).days > bosluk[tur]:
                    R.append({"tur": tur, "hisse": hisse, "t": t})
                son = t                                     # tekrarlar boşluğu uzatır (ilk duyuru sayılır)
    R = pd.DataFrame(R)
    return R[(R.t >= BAS) & (R.t <= BIT + pd.Timedelta(days=1))].reset_index(drop=True) if len(R) else R


# ─────────────────────────────── ölçüm
def olc(R: pd.DataFrame, O: pd.DataFrame, C: pd.DataFrame, xu: pd.Series | None) -> pd.DataFrame:
    gunler = C.index; out = []
    ew = {}
    for _, r in R.iterrows():
        if r.hisse not in C.columns:
            continue
        gun = r.t.normalize()
        i = gunler.searchsorted(gun if r.t.hour * 60 + r.t.minute < 9 * 60 + 30 else gun + pd.Timedelta(days=1))
        if i <= 0 or i >= len(gunler):
            continue
        o, c = O[r.hisse], C[r.hisse]
        tavan = False
        if np.isfinite(o.iat[i]) and np.isfinite(c.iat[i - 1]) and o.iat[i] >= 1.095 * c.iat[i - 1]:
            i += 1; tavan = True
            if i >= len(gunler):
                continue
        pin = o.iat[i]
        if not np.isfinite(pin) or pin <= 0:
            continue
        rej = bool(xu.loc[:gunler[i - 1]].iloc[-1] < xu.loc[:gunler[i - 1]].rolling(50).mean().iloc[-1]) if xu is not None and len(xu.loc[:gunler[i - 1]]) > 50 else None
        sat = {"tur": r.tur, "hisse": r.hisse, "t": r.t, "giris": gunler[i], "tavan_atlandi": tavan, "dusus": rej}
        for h in SP["ufuklar_gun"]:
            j = i + h - 1
            if j >= len(gunler) or not np.isfinite(c.iat[j]):
                sat[f"r{h}"] = np.nan; continue
            sat[f"r{h}"] = c.iat[j] / pin - 1
            key = (i, j)
            if key not in ew:
                ew[key] = float((C.iloc[j] / O.iloc[i] - 1).replace([np.inf, -np.inf], np.nan).dropna().clip(-0.9, 5).mean())
            sat[f"e{h}"] = ew[key]
        out.append(sat)
    return pd.DataFrame(out)


def t_kume(x, gun):
    x = pd.Series(np.asarray(x, float)); mu = x.mean(); s = (x - mu).groupby(np.asarray(gun)).sum(); G = len(s)
    se = math.sqrt((s ** 2).sum() * G / max(G - 1, 1)) / len(x) if G > 2 else np.nan
    return mu / se if se and se > 0 else np.nan


def degerlendir(M: pd.DataFrame) -> pd.DataFrame:
    c = SP["maliyet_gidis_donus"]; out = []
    for tur, g in M.groupby("tur"):
        for h in SP["ufuklar_gun"]:
            x = g.dropna(subset=[f"r{h}"]).copy()
            if not len(x):
                continue
            x["net"] = x[f"r{h}"] - c; x["fazla"] = x["net"] - x[f"e{h}"]; x["gun"] = pd.to_datetime(x.giris)
            d = x[x.dusus == True]  # noqa: E712
            y1, y2 = x[x.gun < "2024-01-01"], x[x.gun >= "2024-01-01"]
            t = t_kume(x.fazla, x.gun)
            out.append({"tur": tur, "ufuk_g": h, "birincil": h == SP["birincil_ufuk"][tur], "n": len(x),
                        "ort_net_%": 100 * x.net.mean(), "fazla_%": 100 * x.fazla.mean(), "kazanan_%": 100 * (x.net > 0).mean(), "t": t,
                        "dusus_n": len(d), "dusus_net_%": 100 * d.net.mean() if len(d) else np.nan,
                        "2021-23_fazla_%": 100 * y1.fazla.mean() if len(y1) else np.nan, "2024-26_fazla_%": 100 * y2.fazla.mean() if len(y2) else np.nan,
                        "tavan_atlanan": int(x.tavan_atlandi.sum()), "p": 0.5 * math.erfc(t / math.sqrt(2)) if np.isfinite(t) else 1.0})
    T = pd.DataFrame(out)
    B = T[T.birincil].copy(); p = B.p.to_numpy(); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]; B.loc[B.index[o], "q"] = np.minimum(q, 1)
    T["q"] = B["q"]; K = SP["kapilar"]
    T["GECTI"] = (T.birincil & (T.n >= K["n_min"]) & (T["fazla_%"] > 0) & (T.t >= K["t_min_gun_kumeli"]) & (T.q <= K["bh_q"])
                  & (T.dusus_n >= K["dusus_n_min"]) & (T["dusus_net_%"] > 0) & (T["2021-23_fazla_%"] > 0) & (T["2024-26_fazla_%"] > 0))
    return T


def rapor(T: pd.DataFrame) -> str:
    ad = {"BEDELSIZ": "Bedelsiz sermaye artırımı", "GERI_ALIM_PROGRAMI": "Pay geri alım programı", "GERI_ALIM_ISLEMI": "Pay geri alım işlemi", "KAR_PAYI": "Kâr payı dağıtımı"}
    L = [f"# 🔎 Olay testi — KAP bildirimleri ({SP['surum']})", "",
         f"Spec `{SP_HASH}` · {SP['donem'][0]} → {SP['donem'][1]} · giriş: bildirimden sonraki ilk alınabilir açılış · maliyet %{100 * SP['maliyet_gidis_donus']:.2f} · kıyas: eşit ağırlıklı BIST", ""]
    for tur in ad:
        g = T[T.tur == tur]
        if not len(g):
            L += [f"## {ad[tur]} — veri yok", ""]; continue
        b = g[g.birincil].iloc[0]
        L += [f"## {ad[tur]} — {'✅ GEÇTİ (canlı ileri teste)' if b.GECTI else '❌ GEÇMEDİ (ELENENLER)'}", "", f"_{SP['olaylar'][tur]}_", "",
              "| Tutma | Olay | Ort. net | Piyasaya göre | Kazanan | t | XU100 düşüşteyken net (n) | 2021-23 | 2024-26 | Tavan atlanan |", "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            v = "**" if r.birincil else ""
            L.append(f"| {v}{r.ufuk_g} gün{v} | {r.n} | %{r['ort_net_%']:+.2f} | %{r['fazla_%']:+.2f} | %{r['kazanan_%']:.0f} | {r.t:+.2f} | %{r['dusus_net_%']:+.2f} ({r.dusus_n}) | %{r['2021-23_fazla_%']:+.2f} | %{r['2024-26_fazla_%']:+.2f} | {r.tavan_atlanan} |")
        L.append("")
    L += ["_Geçme şartı (ön-kayıt, birincil ufuk): ≥40 olay · piyasaya göre fazla getiri > 0, gün-kümeli t ≥ 2, BH q ≤ 0,05 · XU100 düşüşteyken de mutlak net > 0 (≥10 olay) · iki yarıda da fazla getiri > 0. "
          "Nominal TL; hisse evreni bugün listelenenler (kotasyondan çıkanlar yok)._"]
    return "\n".join(L)


def test() -> None:
    import bist_ileri as BI  # noqa: PLC0415
    from bist_veri import CFG as BK, veri_getir  # noqa: PLC0415
    BK.n_bars = 1600
    if not os.path.exists(HAM):
        raise SystemExit("⛔ data/olay/kap_ham.csv yok — önce toplama gerekli (KAP GitHub'dan erişilemiyorsa yerelde: python olay_kap.py --topla).")
    R = olaylari_cikar(pd.read_csv(HAM)); print("olaylar:", R.tur.value_counts().to_dict(), flush=True)
    veri = veri_getir(likit_filtre=False)
    O = pd.DataFrame({s: d["open"] for s, d in veri.items()}); C = pd.DataFrame({s: d["close"] for s, d in veri.items()})
    O.index = C.index = pd.to_datetime(C.index).normalize()
    xu = BI.xu100(1700)
    if xu is not None:
        xu.index = pd.to_datetime(xu.index).normalize()
    M = olc(R, O, C, xu); M.to_csv(f"{KLASOR}/olay_kap_olcum.csv", index=False)
    T = degerlendir(M); T.to_csv(f"{KLASOR}/olay_kap_sonuc.csv", index=False)
    md = rapor(T); open(RAPOR, "w", encoding="utf-8").write(md); print(md)


def selftest() -> None:
    rng = np.random.default_rng(0); idx = pd.bdate_range("2021-01-04", "2026-11-30"); n = 120
    C = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(idx), n)), axis=0)), index=idx, columns=[f"H{i}" for i in range(n)])
    O = C.shift(1).fillna(C)
    xu = C.mean(axis=1)
    for etki, ad in ((0.0, "etkisiz"), (0.04, "gömülü %4")):
        R = pd.DataFrame([{"tur": "BEDELSIZ", "hisse": f"H{rng.integers(n)}", "t": idx[rng.integers(30, len(idx) - 30)] + pd.Timedelta(hours=19)} for _ in range(300)])
        C2 = C.copy()
        if etki:
            for _, r in R.iterrows():
                i = C2.index.searchsorted(r.t.normalize() + pd.Timedelta(days=1)); C2.iloc[i:i + 15, C2.columns.get_loc(r.hisse)] *= 1 + etki
        T = degerlendir(olc(R, O, C2, xu))
        b = T[T.birincil].iloc[0]
        print(f"{ad}: n={b.n} fazla=%{b['fazla_%']:+.2f} t={b.t:+.2f} geçti={b.GECTI}")
        assert b.GECTI == bool(etki), "öz test başarısız"
    print("ÖZ TEST GEÇTİ ✓")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tani", action="store_true"); ap.add_argument("--topla", action="store_true"); ap.add_argument("--deneme", action="store_true"); ap.add_argument("--test", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.tani: raise SystemExit(0 if tani() else 2)
    if a.selftest: selftest()
    if a.topla: topla(deneme=a.deneme)
    if a.test: test()
