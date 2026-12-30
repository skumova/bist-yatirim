"""
BIST GÜNLÜK RAPOR — tek yöntem: öğrenen istatistik modeli (çekirdek + yüksek potansiyel) + karne + varyant denemesi
=============================================================================================

23.12.2026 TEMİZLİĞİ: Eski alım setup'ları (Likidite süpürme, BOS→OTE+FVG, BANKER) 604 hisse · 5 yıl ·
300 permütasyonluk testte rastgele günden iyi çıkmadı (p = 0,82 / 1,0 / 0,69). Kodları silindi; kayıt
ELENENLER.md / elenenler.json'da. Tekrar denenmez.

Bu dosya artık:
* İstatistik Lab'ın en yüksek skorlu 10 hissesini (bist_lab.py) seviyeleri ve GARCH-MC olasılığıyla verir.
  Lab'ın sıralama gücü kanıtlı (IC t ≈ 4,9) ama portföy testi geçmedi (bist_portfoy.py, 23.12.2026):
  düşüşte piyasadan az kaybettirdi, piyasayı anlamlı yenmedi → liste İZLEME amaçlıdır.
* BIST-TREND ileri testini (bist_ileri.py) günlük kaydeder ve karnesini ekler.
* Cuma: haftalık portföy bölümü (haftalik_rapor.py).

Kullanım:
  python bist_alim.py --selftest
  python bist_alim.py --canli --rapor rapor.md [--haftalik] [--tarih YYYY-AA-GG]
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from bist_veri import CFG as BK, atr, veri_getir

warnings.filterwarnings("ignore")


@dataclass
class Cfg:
    mc_yol: int = 5000
    mc_gun: int = 15
    garch_pencere: int = 750
    sermaye: float = 100_000.0


CFG = Cfg()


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



def _tr_simdi() -> datetime:
    return datetime.now(timezone(timedelta(hours=3))).replace(tzinfo=None)


def _yarim_bari_at(veri):
    s = _tr_simdi()
    if s.hour * 60 + s.minute >= 18 * 60 + 10:
        return veri
    return {k: (d.iloc[:-1] if len(d) and d.index[-1].date() >= s.date() else d) for k, d in veri.items()}



def _f(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")



def istatistik_bolumu(veri: dict[str, pd.DataFrame], n: int = 10, defter: bool = True) -> str:
    """bist_lab modeli: en yüksek birleşik skorlu hisseler + seviyeler + MC; seçimleri deftere yazar."""
    import bist_lab as LB  # noqa: PLC0415
    model = LB.model_oku()
    if not model or not model.get("isaret"):
        return ""
    skor = LB.gunun_skorlari(veri, model)
    notr = model.get("secim") == "notr"
    if skor.empty:
        return ""
    aktif = model.get("durum") == "AKTİF"
    tarih = max(d.index[-1] for d in veri.values() if len(d))
    l = [f"## 📈 İSTATİSTİK MODELİ — en yüksek skorlu {n} hisse "
         f"({'🧪 izleme — sıralama kanıtlı, portföy testi geçmedi' if aktif else '🧪 ADAY — izleme'})",
         f"Model {model['tarih']} tarihli lab çalışmasından · kriterler: "
         + ", ".join(LB.ACIKLAMA.get(k, k) for k in model["isaret"]),
         f"Sınav dönemi: en iyi %10 dilimin 10 günlük net piyasa-üstü getirisi "
         f"{(model.get('notr') or {}).get('ust_dilim', float('nan')) * 100 if notr else model.get('ust_dilim_net_fazla', float('nan')) * 100:+.2f}% · "
         f"permütasyon p={(model.get('notr') or {}).get('perm_p', 1) if notr else model.get('perm_p', 1):.3f}"
         + (" · seçim büyüklük-nötr (BIST30 / orta / küçük hisseler eşit yarışır)" if notr else ""), "",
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


def potansiyel_bolumu(veri: dict[str, pd.DataFrame], n: int = 10, defter: bool = True) -> str:
    """Aynı lab'ın ikinci hedefi: 20 günde +%20 (−%10'dan önce) potansiyeli + alım zamanı."""
    import os  # noqa: PLC0415
    import bist_lab as LB  # noqa: PLC0415
    model = LB.model_oku()
    pt = (model or {}).get("potansiyel") or {}
    if not pt.get("isaret"):
        return ""
    skor = LB.gunun_potansiyel(veri, model)
    if skor.empty:
        return ""
    kirilim = pt.get("zamanlama") == "kirilim"
    tarih = max(d.index[-1] for d in veri.values() if len(d))
    a = pt.get("A") or {}
    l = [f"## 🚀 YÜKSEK POTANSİYEL — 20 iş gününde +%20 adayı {n} hisse "
         f"({'✅ sınavı geçti' if pt.get('durum') == 'AKTİF' else '🧪 izleme'})",
         f"Sınav döneminde bu skorun en iyi %10'u: patlama oranı %{a.get('patlama', 0) * 100:.0f} "
         f"(tüm hisselerde %{pt.get('taban', 0) * 100:.0f}) · toplama izi + temel + teknik kriterler · "
         f"zamanlama: **{'KIRILIMDA AL' if kirilim else 'ertesi açılışta al'}**", "",
         "| # | Hisse | Skor | Kapanış | Ne zaman al | Stop (−%10) | Hedef (+%20) | Çıkış |",
         "|---|---|---|---|---|---|---|---|"]
    kayit = []
    for i, (h, sk) in enumerate(skor.head(n).items(), 1):
        d = veri[h]
        c = float(d["close"].iloc[-1])
        z20 = float(d["high"].iloc[-20:].max())
        h20 = float(d["volume"].iloc[-20:].mean())
        if kirilim:
            ne = f"kapanış > {_f(z20)} ve hacim > {h20 * 1.5 / 1e6:,.1f}M lot (10 gün içinde) → ertesi açılış"
            baz = max(c, z20)
        else:
            ne = "ertesi açılış"
            baz = c
        l.append(f"| {i} | **{h}** | {sk:.2f} | {_f(c)} | {ne} | {_f(baz * 0.9)} | {_f(baz * 1.2)} | 20. iş günü |")
        kayit.append({"tarih": str(pd.Timestamp(tarih).date()), "hisse": h, "skor": round(float(sk), 4),
                      "kapanis": round(c, 4), "tetik": round(z20, 4) if kirilim else "", "durum": pt.get("durum")})
    l.append("\n_Stop ve hedef giriş fiyatına göre: −%10 / +%20. Kırılım gelmezse alım yapılmaz. "
             "Kurum bazlı takas verisi ücretsiz kaynakta olmadığından toplama fiyat-hacim izinden ölçülür._")
    if defter:
        yol = "data/lab/potansiyel_defter.csv"
        yeni = pd.DataFrame(kayit)
        if os.path.exists(yol):
            eski = pd.read_csv(yol)
            yeni = pd.concat([eski[eski["tarih"] != yeni["tarih"].iloc[0]], yeni], ignore_index=True)
        yeni.to_csv(yol, index=False)
    return "\n".join(l)


def rapor(veri: dict[str, pd.DataFrame], defter: bool = True) -> str:
    tarih = max(d.index[-1] for d in veri.values() if len(d))
    L = [f"## 🟢 BIST GÜNLÜK RAPOR — {pd.Timestamp(tarih):%d.%m.%Y} kapanışına göre", "",
         "> **Tek yöntem:** her cumartesi kendini yeniden sınayan istatistik modeli (teknik + bilanço + sektör). "
         "Liste izleme amaçlıdır; yayınlanan her seçimin gerçek sonucu karnede ölçülür.", ""]
    try:
        import bist_lab as _LB  # noqa: PLC0415
        dz = _LB.dondurma()
        if dz:
            L += [f"> ❄️ **Varyant denemesi:** {dz['bas']} → {dz['toplama_bitis']} her gün AYNI tarama (sabit model "
                  f"{dz['model_tarih']}). Her liste 20 iş günü sonunda ölçülür; {dz['karar']} tarihinde en iyi varyant standart olur.", ""]
    except Exception:  # noqa: BLE001
        pass
    n = 0
    try:
        ist = istatistik_bolumu(veri, defter=defter)
        if ist:
            L.append(ist); n = ist.count("| **")
    except Exception as e:  # noqa: BLE001
        L.append(f"_İstatistik modeli bölümü üretilemedi: {e}_")
    try:
        pb = potansiyel_bolumu(veri, defter=defter)
        if pb:
            L += ["", "---", "", pb]
    except Exception as e:  # noqa: BLE001
        L.append(f"\n_Yüksek potansiyel bölümü üretilemedi: {e}_")
    L.append(f"\n<!-- aday: {n} -->")
    return "\n".join(L)


def _sentetik(n=900, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
    c = 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
                         "close": c, "volume": rng.integers(1e6, 5e6, n).astype(float)}, index=idx)


def selftest() -> None:
    print("BIST GÜNLÜK RAPOR SELF-TEST\n" + "=" * 60)
    d = _sentetik()
    mc = monte_carlo(d["close"].to_numpy(float), float(d["close"].iloc[-1]), float(d["close"].iloc[-1]) * 0.95,
                     float(d["close"].iloc[-1]) * 1.05, float(d["close"].iloc[-1]) * 1.10, yol=2000)
    assert 0 <= mc["p_h1"] <= 1 and 0 <= mc["p_stop"] <= 1, "MC olasılıkları bozuk"
    print(f"[1] Monte Carlo OK — H1 önce %{100 * mc['p_h1']:.0f}, stop önce %{100 * mc['p_stop']:.0f}")
    import bist_ileri as BI  # noqa: PLC0415
    xu = pd.Series(1000 * np.exp(np.cumsum(np.full(260, 0.002))), index=pd.date_range("2025-12-01", periods=260, freq="B"))
    assert BI.maruziyet(xu).iloc[-1] > 0.5, "yükselen piyasada maruziyet düşük"
    xd = pd.Series(1000 * np.exp(np.cumsum(np.full(260, -0.002))), index=xu.index)
    assert BI.maruziyet(xd).iloc[-1] == 0, "düşen piyasada nakde geçilmedi"
    print("[2] BIST-TREND maruziyeti OK — yükselişte hisse, düşüşte nakit")
    md = rapor({"AAA": d, "BBB": _sentetik(seed=1)}, defter=False)
    assert "kapanışına göre" in md and "<!-- aday:" in md
    print("[3] Rapor biçimi OK")
    print("\nTÜM TESTLER GEÇTİ ✓")


def main() -> None:
    ap = argparse.ArgumentParser(description="BIST günlük rapor")
    ap.add_argument("--canli", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rapor", default=None)
    ap.add_argument("--haftalik", action="store_true", help="--canli: sonuna haftalık portföy bölümünü ekle")
    ap.add_argument("--tarih", default=None, help="--canli: bu günün KAPANIŞINA göre (geçmiş tarama, deftere yazmaz)")
    ap.add_argument("--sermaye", type=float, default=None)
    ap.add_argument("--bar", type=int, default=None)
    a = ap.parse_args()
    if a.sermaye:
        CFG.sermaye = a.sermaye
    if a.bar:
        BK.n_bars = a.bar
    if a.selftest:
        selftest()
    elif a.canli:
        veri = veri_getir()
        if a.tarih:
            kes = pd.Timestamp(a.tarih)
            veri = {k: d[d.index.normalize() <= kes] for k, d in veri.items()}
            veri = {k: d for k, d in veri.items() if len(d) and d.index[-1].normalize() == kes}
        else:
            veri = _yarim_bari_at(veri)
        md = rapor(veri, defter=not a.tarih)
        if not a.tarih:                      # karne: yayınlanmış seçimlerin gerçekleşen sonucu
            try:
                import bist_karne as KR  # noqa: PLC0415
                xu = KR.xu100_indir()
                k = KR.karne(veri, xu, kisa=not a.haftalik)
                if k:
                    md += "\n\n---\n\n" + k
                import varyant as VR  # noqa: PLC0415
                VR.kaydet(veri, max(d.index[-1] for d in veri.values() if len(d)))
                vk = VR.karne(veri, xu)
                if vk:
                    md += "\n\n---\n\n" + vk
                try:
                    sk = VR.secim_karar(veri, xu)   # 24.02.2027'den itibaren onaylı seçim kuralı
                    if sk:
                        md += "\n\n---\n\n" + sk
                except Exception as e:  # noqa: BLE001
                    md += f"\n\n---\n_Seçim kuralı uygulanamadı: {e}_"
            except Exception as e:  # noqa: BLE001
                md += f"\n\n---\n_Karne üretilemedi: {e}_"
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
