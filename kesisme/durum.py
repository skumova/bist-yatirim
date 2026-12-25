"""BIST KESİŞME — şu anki etiket durumu (bilgi amaçlı; sinyal ya da alım önerisi DEĞİL). Yalnız kapanmış mumlar. Çıktı: data/kesisme/durum.csv"""
import os, sys, time
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [KOK, os.path.join(KOK, "kesisme")]
import numpy as np, pandas as pd
from veri import SN, ENDEKS, N, W, CIK, VER, yukle
import arastir as A
def main():
    R = []
    for tf in SN:
        kes = os.path.getmtime(os.path.join(VER, "evren.csv")) * 1000                                       # indirme başlangıcı: sonrasında kapanan mum açık sayılır
        H = {s: a[a[:, 0] + (dict({"1g": 36000, "1h": 5 * 86400 - 43200}).get(tf, SN[tf])) * 1000 <= kes] for s, a in yukle(tf).items() if s not in ENDEKS}; V = {s: A.hazirla(a, tf) for s, a in H.items() if len(a) >= 60}
        son = max(d["t"][-1] for d in V.values()); C = pd.Series({s: d["q20"][-1] for s, d in V.items()}).rank(pct=True)
        for s, d in V.items():
            n = len(d["c"])
            if n < N + 12 or son - d["t"][-1] > 5 * A.GUN or d["bosluk"][-1] != d["bosluk"][max(0, n - 1 - N)]: continue
            O = [z for z in A.olaylar(d) if z[2] == "T0"]; f = d["f"][-1]; i = O[-1][0] if O and f > 0 else None; r = dict(dilim=tf, hisse=s, son=pd.Timestamp(d["t"][-1], unit="ms") + pd.Timedelta(hours=3), fiyat=d["c"][-1], sma20=d["s20"][-1], ciro_mTL=d["q20"][-1] * {"1s": 9, "2s": 5, "4s": 3, "1g": 1, "1h": .2}[tf] / 1e6, ciro_sira=C[s])
            if f <= 0: R.append(dict(r, durum="yesil"))
            elif i is not None and n - 1 - i <= 30:
                k = next((k for k in range(i, min(i + 30, n - 1) + 1) if d["c"][k] > d["s20"][k]), None); w = d["h"], d["l"], d["c"]; a = max(0, n - 300)
                R.append(dict(r, durum="turuncu", turuncu=pd.Timestamp(d["t"][i], unit="ms") + pd.Timedelta(hours=3), mum_once=n - 1 - i, sma_ustu_mum_once=None if k is None else n - 1 - k, yeni_mum=A.yeni_mum(d, i), sar_alt=A.sar(d["h"][a:], d["l"][a:], .02, .2)))
    D = pd.DataFrame(R); D.to_csv(os.path.join(CIK, "durum.csv"), index=False); print(D.to_string())
if __name__ == "__main__": main()
