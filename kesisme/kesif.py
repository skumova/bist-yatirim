"""BIST KESİŞME — 1. adım: veri keşfi. Getiri ÖLÇMEZ; yalnız mum sayısı, düzeltme ve etiket tarihleri. Çıktı: data/kesisme/kesif.txt"""
import os, sys, time
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, KOK)
import numpy as np, pandas as pd
from tvDatafeed import TvDatafeed, Interval as I
from bist_veri import bist_evren_tablosu, HISSE_DISI
CIK = os.path.join(KOK, "data", "kesisme"); os.makedirs(CIK, exist_ok=True); F = open(os.path.join(CIK, "kesif.txt"), "w", encoding="utf-8")
def p(*a): print(*a, flush=True); print(*a, file=F, flush=True)
TF = {"1s": I.in_1_hour, "2s": I.in_2_hour, "4s": I.in_4_hour, "1g": I.in_daily, "1h": I.in_weekly}
N = 300; x = np.arange(N); W = 1 / N + (N - 1 - x.mean()) * (x - x.mean()) / ((x - x.mean()) ** 2).sum()
U = bist_evren_tablosu(["name", "close", "volume", "average_volume_10d_calc", "sector"], 2000)
U = U[~U.name.astype(str).str.upper().isin(HISSE_DISI)]; ciro = U.close * U.average_volume_10d_calc / 1e6
p("evren:", len(U), "hisse · 10g ort. ciro (milyon TL) dilimleri:", {q: round(float(ciro.quantile(q)), 1) for q in (.05, .25, .5, .75, .95)})
tv = TvDatafeed()
S = ["XU100", "THYAO", "ASELS", "GARAN", "SASA", "EREGL", "KCHOL", "BIMAS", "TUPRS", "GUBRF", "SMRTG", "ASTOR"] + list(U.assign(c=ciro).sort_values("c").name.iloc[[20, 100, 200, 300]])
for s in S:
    for ad, tf in TF.items():
        for n in ((5000, 20000) if s == "THYAO" else (5000,)):
            t0 = time.time()
            try: d = tv.get_hist(s, exchange="BIST", interval=tf, n_bars=n)
            except Exception as e: p(s, ad, n, "HATA", repr(e)[:100]); continue
            if d is None or not len(d): p(s, ad, n, "boş"); continue
            o, h, l, c, v = (d[k].values for k in "open high low close volume".split()); g = o[1:] / c[:-1] - 1
            f = np.correlate(h - l, W, "valid") if len(d) >= N else np.array([])
            j = np.where((f[1:] > 0) & (f[:-1] <= 0))[0] + N if len(f) else []
            bos = [f"{d.index[i+1]:%Y-%m-%d} %{g[i]*100:.0f}" for i in np.where(abs(g) > .22)[0]]
            p(f"{s:6s} {ad} istenen {n} gelen {len(d)} · {d.index[0]:%Y-%m-%d %H:%M} → {d.index[-1]:%Y-%m-%d %H:%M} · {time.time()-t0:.1f}s · hacimsiz {int((~(v>0)).sum())} · h==l {int((h==l).sum())} · bozuk {int((h<l).sum()+(o<=0).sum())} · büyük boşluk {len(bos)} {bos[-4:]} · turuncu {len(j)}: {[d.index[i].strftime('%Y-%m-%d %H:%M') for i in j[-6:]]}")
            if s == "THYAO" and n == 5000: p("   son mum saatleri (UTC):", sorted({z.strftime('%H:%M') for z in d.index[-60:]})); p(d.tail(3).to_string())
