"""
BIST LAB PORTFÖY TESTİ — İstatistik Lab skorunun GERÇEK bir portföyde para kazandırıp kazandırmadığı
====================================================================================================

Lab (bist_lab.py) "hangi kriter sıralamayı bilir?" sorusunu IC ile ölçer. Bu dosya bir adım öteye
gider: o kriterlerle her 10 işlem gününde en yüksek skorlu N hisseyi alıp tutan, maliyeti ödeyen,
sermayesi sınırlı bir portföyün ne kazandırdığını ölçer.

ÖN-KAYIT (sonuca bakılmadan yazıldı — 23.12.2026; değişirse spec hash değişir ve rapor bunu gösterir)
-------------------------------------------------------------------------------------------------
* Walk-forward: her yeniden dengeleme tarihi t'de kriterler YALNIZ t'den önce SONUCU BELLİ OLMUŞ
  tarihlerin IC'leriyle seçilir (Benjamini-Hochberg q=0,10, lab ile aynı). En az 30 eğitim tarihi.
  Hiçbir kriter seçilmezse o dönem eşit ağırlıklı likit evren tutulur.
* Portföy  : skoru en yüksek N=10 likit hisse, eşit ağırlık. t+1 açılışında alınır, 10 işlem günü
  sonraki açılışta yeniden dengelenir. Değişen hisseler için taraf başı %0,13 maliyet.
  Seçilen hissenin sonraki verisi yoksa (işlem durdu vb.) getirisi 0 sayılır.
* Kıyas    : aynı tarihlerde eşit ağırlıklı likit BIST evreni (maliyetsiz).
* KAPI (birincil varyant N=10; N=20 yalnız bilgi):
    1) dönem başı fazla getirinin t-istatistiği ≥ 2,0
    2) test döneminin iki yarısında da fazla getiri > 0
    3) yıllık bileşik getiri > kıyasınki
    4) maks. düşüş kıyasınkinden kötü değil (en fazla 5 puan daha derin)
  Dördü de geçerse → "PORTFÖY: GEÇTİ" (ana liste adayı). Değilse → izleme.

Kullanım:
  python bist_portfoy.py --selftest
  python bist_portfoy.py --calistir --bar 1500   # → data/lab/portfoy_testi.md / .json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import bist_lab as LB
from bist_veri import CFG as BK, veri_getir

SPEC = {"N": 10, "N_bilgi": 20, "egitim_min": 30, "bh_q": 0.10, "maliyet_taraf": LB.MALIYET_GIDIS_DONUS / 2,
        "ufuk": LB.UFUK, "kapi": {"t_min": 2.0, "iki_yari": True, "cagr_kiyas_ustu": True, "dd_tolerans": 0.05}}
SPEC_HASH = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()[:12]
DONEM_YIL = 252 / LB.UFUK
CIKTI_MD, CIKTI_JSON = f"{LB.LAB}/portfoy_testi.md", f"{LB.LAB}/portfoy_testi.json"


def _secim(IC: pd.DataFrame, egitim: list) -> dict[str, int]:
    """Eğitim tarihlerindeki IC'lerden BH ile kriter + işaret seçimi (lab ile aynı kural)."""
    E = IC.loc[IC.index.isin(egitim)]
    pler, isaret = {}, {}
    for k in E.columns:
        x = E[k].dropna()
        if len(x) < SPEC["egitim_min"]:
            continue
        t = LB._t(x)
        pler[k] = LB._p_iki_yonlu(t); isaret[k] = 1 if x.mean() > 0 else -1
    sec = LB.benjamini_hochberg(pler, SPEC["bh_q"]) if pler else set()
    return {k: isaret[k] for k in sec}


def _skor_satiri(F, isaret: dict[str, int], u: pd.Series, t) -> pd.Series:
    """birlesik_skor'un yalnız t satırı için aynısı."""
    parcalar = [F[k].loc[t].where(u).rank(pct=True) * s + (1 - s) / 2 for k, s in isaret.items()]
    toplam = sum(p.fillna(0) for p in parcalar); sayi = sum(p.notna().astype(int) for p in parcalar)
    return (toplam / sayi.replace(0, np.nan)).where(sayi >= max(1, len(parcalar) // 2))


def walk_forward(veri: dict[str, pd.DataFrame], N: int) -> pd.DataFrame:
    P = LB.paneller(veri); U = LB.uygunluk(veri, P); F = LB.ozellikler(veri, P); Y = LB.hedef(P, U)
    o = P["open"]; R = (o.shift(-(LB.UFUK + 1)) / o.shift(-1) - 1)          # ham ileri getiri (t+1 → t+11 açılış)
    gecerli = Y.notna().sum(axis=1) >= 30
    tarihler = [t for t in Y.index[gecerli]][260:][::LB.UFUK]
    IC = pd.DataFrame({k: LB.ic_serisi(F[k], Y, U, tarihler) for k in LB.OZELLIKLER})
    satir, onceki = [], set()
    for j, t in enumerate(tarihler):
        egitim = tarihler[:max(j - 1, 0)]                    # t-10'un sonucu t+1'de belli olur → dışarıda
        if len([d for d in egitim if d in IC.index]) < SPEC["egitim_min"]:
            continue
        isaret = _secim(IC, egitim); u = U.loc[t]
        if isaret:
            s = _skor_satiri(F, isaret, u, t).dropna()
            secilen = list(s.nlargest(N).index)
        else:
            secilen = list(u[u].index)                       # kriter yok → evren
        r_port = R.loc[t, secilen].fillna(0.0).mean() if secilen else 0.0
        yeni = set(secilen)
        degisen = (len(yeni - onceki) + len(onceki - yeni)) / max(len(yeni), 1) if onceki else 1.0
        maliyet = degisen * SPEC["maliyet_taraf"]
        r_kiyas = R.loc[t][u & R.loc[t].notna()].mean()
        satir.append({"tarih": t, "port": r_port - maliyet, "kiyas": r_kiyas, "maliyet": maliyet,
                      "kriter_sayisi": len(isaret), "kriterler": ",".join(sorted(isaret)), "hisseler": ",".join(secilen[:N])})
        onceki = yeni
    D = pd.DataFrame(satir).set_index("tarih")
    return D[D.kiyas.notna()]


def metrik(r: pd.Series) -> dict:
    eq = (1 + r).cumprod(); yil = len(r) / DONEM_YIL
    dd = float((eq / eq.cummax() - 1).min())
    cagr = float(eq.iloc[-1] ** (1 / yil) - 1) if yil > 0 else float("nan")
    sh = float(r.mean() / r.std() * math.sqrt(DONEM_YIL)) if r.std() > 0 else float("nan")
    yillik = r.groupby(pd.to_datetime(r.index).year).apply(lambda x: (1 + x).prod() - 1)
    return {"cagr": cagr, "dd": dd, "sharpe": sh, "toplam": float(eq.iloc[-1] - 1),
            "yillik": {int(k): float(v) for k, v in yillik.items()}}


def degerlendir(D: pd.DataFrame) -> dict:
    fz = D.port - D.kiyas; yari = len(fz) // 2
    Mp, Mk = metrik(D.port), metrik(D.kiyas)
    k = SPEC["kapi"]
    kapilar = {"fazla getiri t ≥ 2,0": LB._t(fz) >= k["t_min"],
               "iki yarıda fazla getiri > 0": bool(fz.iloc[:yari].mean() > 0 and fz.iloc[yari:].mean() > 0),
               "yıllık bileşik > kıyas": Mp["cagr"] > Mk["cagr"],
               "maks. düşüş kıyastan en fazla 5 puan derin": Mp["dd"] >= Mk["dd"] - k["dd_tolerans"]}
    return {"donem": [str(D.index[0].date()), str(D.index[-1].date())], "n_donem": len(D),
            "port": Mp, "kiyas": Mk, "fazla_ort": float(fz.mean()), "fazla_t": LB._t(fz),
            "isabet": float((fz > 0).mean()), "ort_maliyet": float(D.maliyet.mean()),
            "kriter_ort": float(D.kriter_sayisi.mean()), "kapilar": {a: bool(b) for a, b in kapilar.items()},
            "gecti": bool(all(kapilar.values()))}


def rapor(sonuc: dict, son: pd.DataFrame) -> str:
    a, b = sonuc["birincil"], sonuc["bilgi"]
    y = lambda x: f"%{100 * x:+.1f}"
    L = [f"## 📊 BIST LAB PORTFÖY TESTİ — {'✅ GEÇTİ' if a['gecti'] else '❌ GEÇMEDİ'}", "",
         f"{sonuc['tarih']} · spec `{SPEC_HASH}` · walk-forward {a['donem'][0]} → {a['donem'][1]} ({a['n_donem']} dönem × 10 işlem günü)", "",
         "| | Yıllık bileşik | Maks. düşüş | Sharpe | Toplam |", "|---|---|---|---|---|",
         f"| **İlk 10 hisse (birincil)** | {y(a['port']['cagr'])} | {y(a['port']['dd'])} | {a['port']['sharpe']:.2f} | {y(a['port']['toplam'])} |",
         f"| İlk 20 hisse (bilgi) | {y(b['port']['cagr'])} | {y(b['port']['dd'])} | {b['port']['sharpe']:.2f} | {y(b['port']['toplam'])} |",
         f"| Kıyas: eşit ağırlıklı likit BIST | {y(a['kiyas']['cagr'])} | {y(a['kiyas']['dd'])} | {a['kiyas']['sharpe']:.2f} | {y(a['kiyas']['toplam'])} |", "",
         f"Dönem başı fazla getiri {y(a['fazla_ort'])} (t = {a['fazla_t']:+.2f}) · kıyası geçen dönem %{100 * a['isabet']:.0f} · "
         f"dönem başı ort. maliyet {y(-a['ort_maliyet'])} · dönem başı ort. kriter sayısı {a['kriter_ort']:.1f}", "",
         "| Yıl | İlk 10 | Kıyas |", "|---|---|---|"]
    for yl in sorted(a["port"]["yillik"]):
        L.append(f"| {yl} | {y(a['port']['yillik'][yl])} | {y(a['kiyas']['yillik'].get(yl, float('nan')))} |")
    L += ["", "**Kapılar (ön-kayıtlı):**"] + [f"- {'✅' if v else '❌'} {k}" for k, v in a["kapilar"].items()]
    L += ["", f"**Son dönemin 10 hissesi ({son.index[-1]:%d.%m.%Y}):** {son.hisseler.iloc[-1]}", "",
          "_Not: Hisse evreni bugün listelenen şirketlerden oluşur (kotasyondan çıkanlar yok) → sonuç hafif iyimser olabilir. "
          "Nominal TL getirisidir; enflasyon düşülmemiştir, karşılaştırma kıyasa göre okunmalıdır. Yatırım tavsiyesi değildir._"]
    return "\n".join(L)


def calistir(veri) -> tuple[dict, str]:
    D10 = walk_forward(veri, SPEC["N"]); D20 = walk_forward(veri, SPEC["N_bilgi"])
    sonuc = {"tarih": datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M"), "spec_hash": SPEC_HASH,
             "spec": SPEC, "birincil": degerlendir(D10), "bilgi": degerlendir(D20)}
    return sonuc, rapor(sonuc, D10)


def selftest() -> None:
    print("PORTFÖY SELF-TEST\n" + "=" * 60)
    BK.min_likit_mtl = 0.0
    s0, _ = calistir(LB._sentetik(seed=1, n=1000))
    print(f"[1] Rastgele veri: fazla t={s0['birincil']['fazla_t']:+.2f} · geçti={s0['birincil']['gecti']}")
    assert not s0["birincil"]["gecti"], "rastgele veride portföy geçti (aşırı uyum)"
    s1, md = calistir(LB._sentetik(seed=2, n=1000, sinyal=0.6))
    print(f"[2] Sinyalli veri: fazla t={s1['birincil']['fazla_t']:+.2f} · geçti={s1['birincil']['gecti']}")
    assert s1["birincil"]["fazla_t"] > 2, "enjekte sinyal portföyde görünmedi"
    # 3) İleri-bakış: t'den sonraki fiyatları bozmak t'deki seçimi değiştirmemeli
    v = LB._sentetik(seed=4, n=1000, sinyal=0.6)
    A = walk_forward(v, 10)
    kes = A.index[len(A) // 2]
    v2 = {k: d.copy() for k, d in v.items()}
    ileri = v2[next(iter(v2))].index > kes + pd.Timedelta(days=40)
    for d in v2.values():
        d.loc[ileri] *= np.random.default_rng(7).uniform(0.5, 1.5, (int(ileri.sum()), 1))
    B = walk_forward(v2, 10)
    ortak = A.index[A.index <= kes]
    assert (A.loc[ortak, "hisseler"] == B.loc[ortak, "hisseler"]).all(), "İLERİ-BAKIŞ: gelecek fiyatlar geçmiş seçimi değiştirdi"
    print(f"[3] İleri-bakış yok — {len(ortak)} dönemin seçimi gelecekten etkilenmiyor")
    print("\n" + md)
    print("\nTÜM TESTLER GEÇTİ ✓")


def main() -> None:
    ap = argparse.ArgumentParser(description="BIST lab portföy testi")
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--calistir", action="store_true")
    ap.add_argument("--bar", type=int, default=1500)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.calistir:
        BK.n_bars = a.bar
        veri = veri_getir(likit_filtre=False)
        sonuc, md = calistir(veri)
        os.makedirs(LB.LAB, exist_ok=True)
        json.dump(sonuc, open(CIKTI_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
        open(CIKTI_MD, "w", encoding="utf-8").write(md)
        print(md)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
