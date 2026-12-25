"""BIST KESİŞME — veri indirme (sıralı, tvDatafeed, exchange=BIST) ve etiket SAYIMI. Getiri ölçmez.
Mumlar kesisme_veri/<dilim>.npz (yalnız çalışma önbelleği, depoya girmez); sayım data/kesisme/sayim.txt + etiketler.csv"""
import os, sys, time, logging
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, KOK)
import numpy as np, pandas as pd
CIK = os.path.join(KOK, "data", "kesisme"); VER = os.path.join(KOK, "kesisme_veri"); os.makedirs(CIK, exist_ok=True); os.makedirs(VER, exist_ok=True)
SN = {"1s": 3600, "2s": 7200, "4s": 14400, "1g": 86400, "1h": 604800}; AD = {"1s": "1 saatlik", "2s": "2 saatlik", "4s": "4 saatlik", "1g": "Günlük", "1h": "Haftalık"}
ENDEKS = ["XU100", "XUTUM"]; N = 300; _x = np.arange(N); W = 1 / N + (N - 1 - _x.mean()) * (_x - _x.mean()) / ((_x - _x.mean()) ** 2).sum()
logging.getLogger("tvDatafeed.main").setLevel(logging.CRITICAL)

def evren():
    from bist_veri import bist_evren_tablosu, HISSE_DISI
    U = bist_evren_tablosu(["name", "close", "volume", "average_volume_10d_calc", "sector"], 2000); return U[~U.name.astype(str).str.upper().isin(HISSE_DISI)].sort_values("name")
def indir(tv, s, tf, n=20000):
    from tvDatafeed import Interval as I
    ar = {"1s": I.in_1_hour, "2s": I.in_2_hour, "4s": I.in_4_hour, "1g": I.in_daily, "1h": I.in_weekly}[tf]
    for d in range(3):
        try: D = tv.get_hist(s, exchange="BIST", interval=ar, n_bars=n)
        except Exception: D = None
        if D is not None and len(D): break
        time.sleep(1 + 2 * d)
    else: return None
    D = D[~D.index.duplicated(keep="last")].sort_index(); t = D.index.tz_localize(time.tzname[0] if time.tzname[0] == "UTC" else "Europe/Istanbul").astype("datetime64[s, UTC]").astype("int64") * 1000
    a = np.c_[np.asarray(t, float), D[["open", "high", "low", "close", "volume"]].values.astype(float)]
    return a[(a[:, 1:5] > 0).all(1) & (a[:, 2] >= a[:, 3])]
def yukle(tf):
    z = np.load(os.path.join(VER, tf + ".npz")); return {k: z[k] for k in z.files}
def main():
    from tvDatafeed import TvDatafeed
    tv = TvDatafeed(); U = evren(); S = ENDEKS + list(U.name); t0 = time.time(); p = lambda *a: print(*a, flush=True); p("evren", len(U)); V = {tf: {} for tf in SN}; yok = []
    U.to_csv(os.path.join(VER, "evren.csv"), index=False)
    for k, s in enumerate(S, 1):
        for tf in SN:
            a = indir(tv, s, tf)
            if a is None: yok.append(s + ":" + tf)
            else: V[tf][s] = a
        if k % 50 == 0: p(f"{k}/{len(S)} · {(time.time()-t0)/60:.1f} dk · eksik {len(yok)}")
    for tf in SN: np.savez_compressed(os.path.join(VER, tf + ".npz"), **V[tf])
    Y = [f"Evren {len(U)} hisse · indirme {(time.time()-t0)/60:.0f} dk · alınamayan {len(yok)}: {yok[:30]}"]; R = []
    for tf in SN:
        say = 0; uz = []
        for s, a in V[tf].items():
            if s in ENDEKS: continue
            uz.append(len(a))
            if len(a) < N + 12: continue
            f = np.correlate(a[:, 2] - a[:, 3], W, "valid"); say += 1
            for j in np.where((f[1:] > 0) != (f[:-1] > 0))[0] + N:
                if j >= N - 1 + 10: R.append((tf, s, pd.Timestamp(a[j, 0], unit="ms"), "turuncu" if f[j-N+1] > 0 else "yesil"))
        E = pd.DataFrame([r for r in R if r[0] == tf and r[3] == "turuncu"], columns="dilim hisse zaman tur".split()); bos = sum(((a[1:, 1] / a[:-1, 4] < .7) & (a[1:, 0] > 1.2623e12)).sum() for a in V[tf].values())
        Y += [f"\n{AD[tf]}: {len(uz)} hisse, mum sayısı ortanca {int(np.median(uz))} (en az {min(uz)}, en çok {max(uz)}), 312+ mumu olan {say} · 2010 sonrası %30'dan büyük düşüş boşluğu: {bos}",
              f"  turuncu {len(E)} · {E.hisse.nunique()} hissede · farklı hafta {E.zaman.dt.to_period('W').nunique()} · yıllara göre {E.zaman.dt.year.value_counts().sort_index().to_dict()}"]
    pd.DataFrame(R, columns="dilim hisse zaman tur".split()).to_csv(os.path.join(CIK, "etiketler.csv"), index=False)
    open(os.path.join(CIK, "sayim.txt"), "w", encoding="utf-8").write("\n".join(Y)); p("\n".join(Y))
if __name__ == "__main__": main()
