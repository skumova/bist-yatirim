"""KESİŞME haritası (spec_kesisme_v3.json): hangi dilimde, hangi şartta tuttu / yanıldı. Çıktı: sonuc/kesisme/harita_*"""
import os, sys, json, time, hashlib, itertools
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [KOK, os.path.join(KOK, "kesisme")]
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, ogren as K
CIK = os.environ.get("KESISME_CIKTI", os.path.join(KOK, "sonuc", "kesisme")); HASH = hashlib.sha256(open(os.path.join(KOK, "kesisme", "spec_kesisme_v3.json"), "rb").read()).hexdigest()[:12]
SN = {"1h": 3600, "2h": 7200, "3h": 10800, "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400, "3d": 259200}
BANT = {"kısa (1-3 saat)": ["1h", "2h", "3h"], "orta (4-12 saat)": ["4h", "6h", "8h", "12h"], "uzun (1-3 gün)": ["1d", "3d"]}
GIR = ["T0", "T1", "T2", "Y0"]; N, BEKLE, ISIN = K.N, 30, 10
K.DILIM["1h"] = ("2022-01-01", 3600)
for _t, _s in SN.items(): K.DILIM.setdefault(_t, ("2022-01-01", _s))
EK = {"baska_dilim": "başka bir zaman diliminde de 7 gün içinde turuncu var", "sar_birlesik": "SAR'lar tek noktada birleşmiş", "alt_bant": "fiyat LRC alt bandının altında", "ust_bant": "fiyat LRC üst bandının üstünde", "dev_pump": "hesaptan çıkan eski mum dev bir pump (10 ATR üstü)"}
ISIM = K.ISIM + list(EK) + ["d_" + t for t in SN]; AD = {**K.KOSUL, **EK, **{"d_" + t: t + " dilimi" for t in SN}}

def topla(a, sn):
    if sn in (3600,): return a
    g = a[:, 0].astype("int64") // (sn * 1000); b = np.r_[0, np.where(np.diff(g))[0] + 1]; s = np.r_[b[1:], len(a)] - 1
    r = np.c_[g[b] * sn * 1000., a[b, 1], np.maximum.reduceat(a[:, 2], b), np.minimum.reduceat(a[:, 3], b), a[s, 4], np.add.reduceat(a[:, 5], b)]
    adim = np.median(np.diff(a[:200, 0])); r = r[:-1] if a[-1, 0] + adim < (g[-1] + 1) * sn * 1000 else r       # kapanmamış son mum atılır
    return r[1:] if a[0, 0] > g[0] * sn * 1000 else r
def tsi(c):
    m = pd.Series(c).diff().fillna(0); E = lambda x: x.ewm(span=9, adjust=False).mean().ewm(span=3, adjust=False).mean(); v = (E(m) / E(m.abs()).replace(0, np.nan)).fillna(0).values
    w = 1 / 10 + 4.5 * (np.arange(10) - 4.5) / 82.5; return v[-11:-1] @ w, v[-10:] @ w
def sar_son(h, l, a0, am):
    up = True; s, ep, af = l[0], h[0], a0
    for i in range(1, len(h)):
        s += af * (ep - s)
        if up:
            s = min(s, l[i-1], l[max(i-2, 0)])
            if l[i] < s: up, s, ep, af = False, max(ep, h[i]), l[i], a0
            elif h[i] > ep: ep = h[i]; af = min(af + a0, am)
        else:
            s = max(s, h[i-1], h[max(i-2, 0)])
            if h[i] > s: up, s, ep, af = True, min(ep, l[i]), h[i], a0
            elif l[i] < ep: ep = l[i]; af = min(af + a0, am)
    return s
def olaylar(d):
    f = d["f"]; n = len(f); ev = []
    if n < N + ISIN + 2: return ev
    g = f > 0; dg = np.where(g[N:] != g[N-1:-1])[0] + N; onc = N - 1
    for i in dg:
        if i >= N - 1 + ISIN:
            if not g[i]: ev.append((i, i - onc, "Y0", i))
            else:
                y = i - onc; ev.append((i, y, "T0", i)); s = min(i + BEKLE, n - 1); t1 = t2 = None; dip = False
                for k in range(i, s + 1):
                    if not g[k]: break
                    if t1 is None and d["c"][k] > d["s20"][k]: t1 = k
                    if k > i and t2 is None:
                        dip |= d["l"][k] < d["l"][i]
                        if dip and d["c"][k] > d["c"][i]: t2 = k
                if t1 is not None: ev.append((i, y, "T1", t1))
                if t2 is not None: ev.append((i, y, "T2", t2))
        onc = i
    return ev
def ekler(d, i, k, c, tf, tur):
    a = max(0, k - 299); h, l, cc = d["h"][a:k+1], d["l"][a:k+1], d["c"][a:k+1]; A = d["atr"][k]; t = d["t"][k] + SN[tf] * 1000
    s = [sar_son(h, l, .02, .2), sar_son(h, l, .03, .2), sar_son(h, l, .01, .1)]
    H, L = d["h"][k-N+1:k+1], d["l"][k-N+1:k+1]; ust = float(H @ K.W) + np.abs(H - H.mean()).mean(); alt = float(L @ K.W) - np.abs(L - L.mean()).mean()
    bd = any(o != tf and any(t - 7 * K.GUN <= z <= t for z in tur.get((c, o), ())) for o in SN)
    return [bd, max(s) - min(s) <= .5 * A, cc[-1] < alt, cc[-1] > ust, d["h"][i-N] - d["l"][i-N] > 10 * d["atr"][i]] + [o == tf for o in SN]
def tablo(V, tf, pz, tur):
    sn = SN[tf] * 1000; simdi = max(d["t"][-1] for d in V.values()); isim = sorted(V); bas = np.array([V[c]["t"][0] for c in isim]); onb = {}; R = []; X = []
    for d in V.values(): d["bitti"] = d["t"][-1] < simdi - 3 * max(sn, K.GUN)
    for c in isim:
        d = V[c]
        for i, y, e, k in olaylar(d):
            r = K.islem(d, k); t = d["t"][k]
            if not r: continue
            h0 = np.log(d["q20"][k] + 1); ad = []; kon = []
            for z in np.where(bas <= t - 60 * sn)[0]:
                e2 = V[isim[z]]
                if e2 is d: continue
                p = int((t - e2["t"][0]) // sn)
                if p >= len(e2["t"]) or e2["t"][p] != t:
                    p = int(np.searchsorted(e2["t"], t))
                    if p < 60 or p >= len(e2["t"]) or e2["t"][p] != t: continue
                ad.append((abs(np.log(e2["q20"][p] + 1) - h0), z, p))
            for _, z, p in sorted(ad)[:15]:
                if len(kon) == 5: break
                if (z, p) not in onb: onb[z, p] = K.islem(V[isim[z]], p)
                if onb[z, p]: kon.append(onb[z, p])
            if len(kon) < 3: continue
            E = d["o"][k+1]; m = min(max(3 * d["atr"][k] / E, .05), .25); son = min(len(d["c"]), k + 1 + K.UFUK); H = d["h"][k+1:son]; j = int(H.argmax())
            R.append((tf, c, e, d["t"][i], t, t + sn, y, d["q20"][k] * K.GUN / sn, m, r[0], r[1], j + 1, d["l"][k+1:k+2+j].min() / E - 1, np.mean([x[0] for x in kon]), np.mean([x[1] >= .1 for x in kon]), np.mean([x[1] >= .3 for x in kon]), d["t"][r[2]] + sn))
            q = K.kosullar(d, i, y, k, tf, pz); ts = tsi(d["c"][max(0, k-299):k+1]); q[K.ISIM.index("tsi_arti")] = ts[1] > 0; q[K.ISIM.index("tsi_donus")] = ts[1] < 0 and ts[1] > ts[0]
            X.append(q + ekler(d, i, k, c, tf, tur))
    return R, X
KOL = "dilim coin giris etiket t karar evre hacim risk net tepe tepe_mum once_dusus kon k10 k30 bitis".split()
def ozet(E):
    if len(E) == 0: return dict(n=0)
    _, ha = np.unique(E.t.values // (7 * K.GUN), return_inverse=True); D = ((E.net - E.kon) / E.risk).values
    return dict(n=len(E), coin=E.coin.nunique(), kazanan=(E.net > 0).mean() * 100, net=E.net.mean() * 100, kon=E.kon.mean() * 100, fark=(E.net - E.kon).mean() * 100, t=K.kt(D, ha), t_net=K.kt((E.net / E.risk).values, ha), y10=(E.tepe >= .1).mean() * 100, k10=E.k10.mean() * 100, y30=(E.tepe >= .3).mean() * 100, k30=E.k30.mean() * 100, once_dusus=E.once_dusus.median() * 100, tepe_mum=E.tepe_mum.median())
def ogren(T, X, m):
    en = (1.5, None)
    for e in GIR:
        g = np.where(m & (T.giris.values == e))[0]
        if len(g) < 40: continue
        net, D = (T.net / T.risk).values[g], ((T.net - T.kon) / T.risk).values[g]; _, ha = np.unique(T.t.values[g] // (7 * K.GUN), return_inverse=True); x = X[g]
        def puan(s):
            if s.sum() < 40: return -9
            h = ha[s]; return -9 if len(np.unique(h)) < 12 else min(K.kt(net[s], h), K.kt(D[s], h))
        J = range(x.shape[1]); L = [((j,), puan(x[:, j])) for j in J]; iki = [((a, b), puan(x[:, a] & x[:, b])) for a, b in itertools.combinations(J, 2)]
        uc = {tuple(sorted(set(k) | {j})) for k, _ in sorted(iki, key=lambda z: -z[1])[:25] for j in J if j not in k}
        for k, p in L + iki + [(k, puan(x[:, k].all(1))) for k in uc]:
            if p - .15 * (len(k) - 1) > en[0]: en = (p - .15 * (len(k) - 1), (e, k, round(float(p), 2)))
    return en[1]
def uyan(T, X, r): return (T.giris.values == r[0]) & X[:, list(r[1])].all(1)
def cumle(r): return f"{r[0]}: " + " + ".join(AD[ISIM[j]] for j in r[1]) if r else "yok"
def yuruyen(T, X):
    t0, t1 = T.t.min(), T.t.max(); z = t0 + .4 * (t1 - t0); s = np.zeros(len(T), bool); G = []
    while z < t1:
        r = ogren(T, X, T.bitis.values <= z)
        if r: s |= uyan(T, X, r) & (T.karar.values > z) & (T.karar.values <= z + K.ADIM)
        G.append((str(pd.Timestamp(int(z), unit="ms").date()), cumle(r))); z += K.ADIM
    E = T[s]; o = ozet(E); o["gecti"] = False
    if o["n"]:
        a, b = E[E.t < E.t.median()], E[E.t >= E.t.median()]; o["gecti"] = bool(o["n"] >= 60 and o["net"] > 0 and o["fark"] > 0 and o["t"] >= 2.4 and len(a) and a.net.mean() > 0 and b.net.mean() > 0)
    return o, G
def etki(T, X):
    from math import erfc, sqrt
    g = T.giris.values == "T0"; D = ((T.net - T.kon) / T.risk).values; bol = T.t.min() + .6 * (T.t.max() - T.t.min()); L = []
    _, ha = np.unique(T.t.values // (7 * K.GUN), return_inverse=True)
    for j in range(len(ISIM)):
        a, b = g & X[:, j], g & ~X[:, j]
        if a.sum() < 60 or b.sum() < 60: continue
        w = np.where(a, 1 / a.sum(), 0) - np.where(b, 1 / b.sum(), 0); v = w * (D - np.where(a, D[a].mean(), D[b].mean())); s = np.bincount(ha, v); f = D[a].mean() - D[b].mean(); t = f / np.sqrt((s ** 2).sum())
        e = T.t.values < bol; h = [D[a & q].mean() - D[b & q].mean() if (a & q).sum() >= 15 and (b & q).sum() >= 15 else np.nan for q in (e, ~e)]
        L.append(dict(kosul=ISIM[j], n=int(a.sum()), net_var=T.net.values[a].mean() * 100, net_yok=T.net.values[b].mean() * 100, fark_R=f, t=t, ilk=h[0], son=h[1], p=erfc(abs(t) / sqrt(2))))
    L.sort(key=lambda z: z["p"]); m = len(L); q = 1.
    for i in range(m - 1, -1, -1): q = min(q, L[i]["p"] * m / (i + 1)); L[i]["q"] = q
    for z in L: z["dogru"] = bool(z["q"] < .1 and abs(z["t"]) >= 2 and z["ilk"] * z["son"] > 0)
    return L
def main():
    from elenen_kontrol import kontrol; kontrol(HASH, "KESISME-HARITA-v3"); t0 = time.time(); C = K.coinler(); p = lambda *a: print(*a, flush=True)
    def cek(tf):
        with ThreadPoolExecutor(12) as ex: return {c: a for c, a in zip(C, ex.map(lambda c: K.mumlar(c, tf), C)) if a is not None}
    G, S = cek("1d"), cek("1h"); p(f"veri: {len(C)} coin · {(time.time()-t0)/60:.1f} dk")
    pz, gen = K.piyasa({c: K.hazirla(a) for c, a in G.items()}); hz = lambda tf: {c: K.hazirla(b) for c, a in (G if tf in ("1d", "3d") else S).items() for b in [a if tf in ("1h", "1d") else topla(a, SN[tf])] if len(b) >= 60}
    tur = {}
    for tf in SN:
        for c, d in hz(tf).items():
            z = [d["t"][i] + SN[tf] * 1000 for i, _, e, k in olaylar(d) if e == "T0"]
            if z: tur[c, tf] = z
    p(f"etiketler: {(time.time()-t0)/60:.1f} dk"); R = []; X = []
    for tf in SN: r, x = tablo(hz(tf), tf, pz, tur); R += r; X += x; p(f"{tf}: {len(r)} olay · {(time.time()-t0)/60:.1f} dk")
    T = pd.DataFrame(R, columns=KOL); X = np.array(X, bool); O = {"spec": HASH, "dilim": {}, "bant": {}}; U = T.assign(kosullar=["|".join(np.array(ISIM)[x]) for x in X]); U.to_csv(os.path.join(CIK, "harita_olaylar.csv.gz"), index=False)
    p("\n=== DİLİM × GİRİŞ (net / benzer coin / t_fark · +%10 gören/kontrol · +%30 gören/kontrol · zirveden önce ortanca düşüş · zirve mumu)")
    for tf in SN:
        for e in GIR:
            o = ozet(T[(T.dilim == tf) & (T.giris == e)]); O["dilim"][tf + " " + e] = o
            if o["n"]: p(f"{tf:>3} {e} n={o['n']:5d} coin={o['coin']:3d} kaz%{o['kazanan']:.0f} net{o['net']:+.2f} kon{o['kon']:+.2f} t{o['t']:+.1f} | {o['y10']:.0f}/{o['k10']:.0f} | {o['y30']:.0f}/{o['k30']:.0f} | {o['once_dusus']:.1f} | {o['tepe_mum']:.0f}")
    for b, L in BANT.items():
        m = T.dilim.isin(L).values; t, x = T[m].reset_index(drop=True), X[m]; o, g = yuruyen(t, x); r = ogren(t, x, np.ones(len(t), bool)); et = etki(t, x)
        O["bant"][b] = dict(sinav=o, secimler=g, simdiki=cumle(r), kural=r and dict(giris=r[0], kosul=[ISIM[j] for j in r[1]], puan=r[2]), etki=et)
        p(f"\n=== {b}: görülmemiş sınav", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items()}); p("şimdiki kural:", cumle(r)); [p("  ", *z) for z in g]
        for z in et[:14]: p(f"   {'✔' if z['dogru'] else ' '} {z['kosul']:18s} n={z['n']} net var/yok {z['net_var']:+.2f}/{z['net_yok']:+.2f} farkR {z['fark_R']:+.3f} t{z['t']:+.1f} q={z['q']:.2f} ilk/son {z['ilk']:+.2f}/{z['son']:+.2f}")
    json.dump(O, open(os.path.join(CIK, "harita.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); p(f"süre {(time.time()-t0)/60:.1f} dk")
if __name__ == "__main__": main()
