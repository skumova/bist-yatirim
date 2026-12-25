"""BIST KESİŞME araştırması (spec_kesisme_bist_v1.json). Çıktı: data/kesisme/sonuc.json, olaylar.csv.gz"""
import os, sys, json, time, hashlib, itertools
from math import erfc, sqrt
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [KOK, os.path.join(KOK, "kesisme")]
import numpy as np, pandas as pd
from veri import SN, AD, ENDEKS, N, W, CIK, yukle
SPEC = os.path.join(KOK, "kesisme", "spec_kesisme_bist_v1.json"); HASH = hashlib.sha256(open(SPEC, "rb").read()).hexdigest()[:12]
YUZDE, KAPI_T, EK = False, 2.4, ""                                       # v2 (arastir2.py): mum boyu kapanışa oranla, t eşiği 2,7
MAL, BEKLE, ISIN, GUN = .0025, 30, 10, 86400000; UFUK = {"1s": 90, "2s": 90, "4s": 90, "1g": 90, "1h": 26}; KUME = {"1s": 7, "2s": 7, "4s": 28, "1g": 56, "1h": 182}
GIR = ["T0", "T1", "T2", "Y0"]; BANT = {"kısa (1-2 saat)": ["1s", "2s"], "orta (4 saat)": ["4s"], "uzun (günlük-haftalık)": ["1g", "1h"]}; BAS = pd.Timestamp("2010-01-01").value // 10**6
KOSUL = {"yesil_uzun": "yeşil evre en az 20 mum sürmüş", "yesil_kisa": "yeşil evre 5 mumdan kısa", "yeni_mum": "turuncu, yeni bir büyük mumla gelmiş", "eski_mum": "turuncu, eski büyük mumun hesaptan çıkmasıyla gelmiş",
 "mum_yesil": "karar mumu yeşil", "guclu_govde": "güçlü gövdeli yeşil mum", "alt_fitil": "uzun alt fitil", "ust_fitil_yok": "üst fitil kısa", "yutan": "yutan yeşil mum", "buyuk_mum": "mum normalden büyük", "uc_yesil": "son 3 mumun hepsi yükselmiş",
 "kirilim": "son 20 mumun tepesi kırılmış", "yukselen_dip": "dipler yükseliyor", "cift_dip": "çift dip", "supurme": "dip süpürülüp geri alınmış", "sikisma": "fiyat dar bantta sıkışmış", "dip_bolgesi": "fiyat 50 mumluk aralığın alt üçte birinde", "tepe_bolgesi": "fiyat 50 mumluk aralığın üst üçte birinde",
 "ust20": "fiyat 20'lik ortalamanın üstünde", "ust50": "fiyat 50'lik ortalamanın üstünde", "ust200": "fiyat 200'lük ortalamanın üstünde", "trend": "20'lik ortalama 50'liğin üstünde", "sar_alt": "SAR fiyatın altında", "yavas_sar_alt": "yavaş SAR fiyatın altında", "tsi_arti": "TSI sıfırın üstünde", "tsi_donus": "TSI eksiden yukarı dönüyor", "ust_lrc": "fiyat LRC çizgisinin üstünde", "lrc_yukari": "LRC çizgisi yukarı eğimli",
 "hacim_artis": "hacim ortalamanın en az 2 katı", "hacim_sakin": "hacim kurumuş (ortalamanın yarısından az)", "hacim_dusuk": "düşük cirolu hisse (en alt üçte bir)", "hacim_yuksek": "yüksek cirolu hisse (en üst üçte bir)",
 "piyasa_genis": "hisselerin yarısından fazlası 50 günlük ortalamasının üstünde", "piyasa_dipte": "hisselerin %25'inden azı 50 günlük ortalamasının üstünde", "piyasa_iyilesiyor": "yükselen hisse oranı bir haftada artmış", "xu_ust50": "XU100 50 günlük ortalamasının üstünde", "xu_ust200": "XU100 200 günlük ortalamasının üstünde", "xu_hafta_arti": "XU100 son 5 günde artıda"}
ISIM = list(KOSUL)
ort = lambda v, k: pd.Series(v).rolling(k).mean().values
gun = lambda t: (np.asarray(t, "int64") + 3 * 3600000) // GUN                   # TR takvim günü

def hazirla(a, tf):
    t, o, h, l, c, v = a.T; n = len(c); t = t.astype("int64"); r = (h - l) / c if YUZDE else h - l; f = np.full(n, np.nan); lrc = np.full(n, np.nan)
    if n >= N: f[N-1:] = np.correlate(r, W, "valid"); lrc[N-1:] = np.correlate(c, W, "valid"); f[abs(f) < 1e-9 * (1 if YUZDE else c)] = 0
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); g = gun(t); q = c * v
    y = np.r_[True, g[1:] != g[:-1]]; ref = pd.Series(np.where(y, pc, np.nan)).ffill().values                # önceki işlem gününün kapanışı
    bosluk = np.cumsum(np.r_[False, (o[1:] / c[:-1] < .7) | (o[1:] / c[:-1] > 1.4)])                        # düzeltilmemiş bölünme/bedelsiz
    return dict(r=r, bosluk=bosluk, t=t, g=g, key=g if tf in ("1g", "1h") else t, o=o, h=h, l=l, c=c, q=q, f=f, lrc=lrc, ref=ref, s20=ort(c, 20), s50=ort(c, 50), s200=ort(c, 200), atr=ort(tr, 14), q20=ort(q, 20),
                taban=(h == l) & (c / ref - 1 <= -.045), alinmaz=(o / ref - 1 >= .09) | ((h == l) & (c / ref - 1 >= .045)), tf=tf)
def olaylar(d):
    f = d["f"]; n = len(f); ev = []
    if n < N + ISIN + 2: return ev
    g = f > 0; onc = N - 1
    for i in np.where(g[N:] != g[N-1:-1])[0] + N:
        if i >= N - 1 + ISIN:
            y = i - onc
            if not g[i]: ev.append((i, y, "Y0", i))
            else:
                ev.append((i, y, "T0", i)); t1 = t2 = None; dip = False
                for k in range(i, min(i + BEKLE, n - 1) + 1):
                    if not g[k]: break
                    if t1 is None and d["c"][k] > d["s20"][k]: t1 = k
                    if k > i and t2 is None:
                        dip |= d["l"][k] < d["l"][i]
                        if dip and d["c"][k] > d["c"][i]: t2 = k
                if t1 is not None: ev.append((i, y, "T1", t1))
                if t2 is not None: ev.append((i, y, "T2", t2))
        onc = i
    return [z for z in ev if d["bosluk"][z[3]] == d["bosluk"][max(0, z[0] - N)]]
def islem(d, i):
    """i kapanınca i+1 açılışında alım → (net, en yüksek artış, çıkış mumu, risk); alınamıyor ya da sonucu belli değilse None"""
    n = len(d["c"]); U = UFUK[d["tf"]]
    if i + 1 >= n or d["alinmaz"][i+1]: return None
    E, A = d["o"][i+1], d["atr"][i]
    if not (E > 0 and A > 0): return None
    son = min(n, i + 1 + U); m = min(max(3 * A / E, .05), .25); st, tp = E * (1 - m), E * (1 + m); yari = False; g = 0.; z = E; bek = sure = False; x = None
    for k in range(i + 1, n):
        o, h, l, c = d["o"][k], d["h"][k], d["l"][k], d["c"][k]
        if d["taban"][k]:                                                   # taban kilidi: satılamaz
            bek |= l <= st or k >= son - 1; continue
        if bek: x = o; break
        if l <= st: x = min(o, st); break                                   # aynı mumda stop ve hedef varsa stop
        if not yari and h >= tp: yari = True; g = .5 * (max(tp, o) / E - 1); st = max(st, E)
        z = max(z, c)
        if yari: st = max(st, z - 3 * A)
        if k >= son - 1: x = c; sure = True; break
    if x is None or (sure and i + 1 + U > n) or d["bosluk"][k] != d["bosluk"][i]: return None
    return g + (.5 if yari else 1.) * (x / E - 1) - 2 * MAL, d["h"][i+1:max(k, i + 1) + 1].max() / E - 1, k, m
def sar(h, l, a0, am):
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
    return up
def tsi(c):
    m = pd.Series(c).diff().fillna(0); E = lambda x: x.ewm(span=9, adjust=False).mean().ewm(span=3, adjust=False).mean(); v = (E(m) / E(m.abs()).replace(0, np.nan)).fillna(0).values
    w = 1 / 10 + 4.5 * (np.arange(10) - 4.5) / 82.5; return v[-11:-1] @ w, v[-10:] @ w
def yeni_mum(d, i):
    r = d["r"]; return bool(W[-1] * (r[i] - r[max(0, i-20):i].mean()) >= -W[0] * (r[i-N] - r[i-N+1:i].mean()))
def kosullar(d, i, y, k, pz, sira):
    a = max(0, k - 299); o, h, l, c, q = (d[z][a:k+1] for z in "ohlcq"); R = h[-1] - l[-1]; A = d["atr"][k]; g = c[-1] > o[-1]; ust = h[-1] - max(o[-1], c[-1]); alt = min(o[-1], c[-1]) - l[-1]; yeni = yeni_mum(d, i)
    b = pd.Series(c[-120:]); bw = (b.rolling(20).std() / b.rolling(20).mean()).values; hi, lo = h[-50:].max(), l[-50:].min(); yer = (c[-1] - lo) / (hi - lo) if hi > lo else .5; ts = tsi(c); d1, d2 = l[-8:].min(), l[-35:-10].min(); sq = d["q20"][k-1]
    D = dict(yesil_uzun=y >= 20, yesil_kisa=y < 5, yeni_mum=yeni, eski_mum=not yeni, mum_yesil=g, guclu_govde=g and c[-1] - o[-1] >= .6 * R, alt_fitil=R > 0 and alt >= .5 * R, ust_fitil_yok=ust <= .15 * R, yutan=g and c[-2] < o[-2] and c[-1] >= o[-2] and o[-1] <= c[-2],
      buyuk_mum=R >= 1.5 * A, uc_yesil=c[-1] > c[-2] > c[-3] > c[-4], kirilim=c[-1] > h[-21:-1].max(), yukselen_dip=l[-10:].min() > l[-30:-10].min(), cift_dip=abs(d1 / d2 - 1) < .03 and h[-25:].max() > 1.08 * d1 and c[-1] > 1.02 * d1, supurme=l[-3:].min() < l[-23:-3].min() < c[-1],
      sikisma=bw[-1] <= np.nanquantile(bw, .25), dip_bolgesi=yer < 1/3, tepe_bolgesi=yer > 2/3, ust20=c[-1] > d["s20"][k], ust50=c[-1] > d["s50"][k], ust200=c[-1] > d["s200"][k], trend=d["s20"][k] > d["s50"][k], sar_alt=sar(h, l, .02, .2), yavas_sar_alt=sar(h, l, .01, .1), tsi_arti=ts[1] > 0, tsi_donus=ts[1] < 0 and ts[1] > ts[0],
      ust_lrc=c[-1] > d["lrc"][k], lrc_yukari=d["lrc"][k] > d["lrc"][k-5], hacim_artis=q[-1] >= 2 * sq, hacim_sakin=q[-1] < .5 * sq, hacim_dusuk=sira <= 1/3, hacim_yuksek=sira > 2/3, **pz(d["t"][k], d["tf"]))
    return [bool(D[z]) for z in ISIM]
def piyasa(G, xu):
    g0 = min(d["g"][0] for d in G.values()); L = max(max(d["g"][-1] for d in G.values()), xu["g"][-1]) - g0 + 1; say = np.zeros(L); top = np.zeros(L)
    for d in G.values(): m = np.isfinite(d["s50"]); np.add.at(top, d["g"][m] - g0, 1); np.add.at(say, d["g"][m] - g0, d["c"][m] > d["s50"][m])
    m = (top >= 10) & np.isin(np.arange(L) + g0, xu["g"]); gg = np.where(m)[0] + g0; gen = say[m] / top[m]; xc = pd.DataFrame({k: xu[k] for k in ("c", "s50", "s200")}, index=xu["g"]).loc[gg]; c = xc.c.values; s50, s200 = xc.s50.values, xc.s200.values
    def pz(t, tf):
        son = gun(t) + dict({"1g": 0, "1h": 4}).get(tf, -1); j = int(np.searchsorted(gg, son, "right")) - 1     # o an KAPANMIŞ son işlem günü
        if j < 5: return dict.fromkeys(ISIM[-6:], False)
        return dict(piyasa_genis=gen[j] > .5, piyasa_dipte=gen[j] < .25, piyasa_iyilesiyor=gen[j] > gen[j-5], xu_ust50=c[j] > s50[j], xu_ust200=c[j] > s200[j], xu_hafta_arti=c[j] > c[j-5])
    return pz, gen
KOL = "dilim hisse giris etiket t bitis evre ciro sira risk net tepe kon kon_tepe xu".split()
def tablo(V, xu, tf, pz):
    isim = sorted(V); R = []; X = []; onb = {}; alinmadi = 0; konum = {s: {int(z): j for j, z in enumerate(V[s]["key"])} for s in isim}
    for s in isim:
        d = V[s]
        for i, y, e, k in olaylar(d):
            t = d["t"][k]
            if t < BAS: continue
            r = islem(d, k)
            if r is None: alinmadi += int(k + 1 < len(d["c"]) and d["alinmaz"][k+1]); continue
            h0 = np.log(d["q20"][k] + 1); ad = []
            for s2 in isim:
                p = konum[s2].get(int(d["key"][k]))
                if s2 != s and p is not None and p >= 60: ad.append((abs(np.log(V[s2]["q20"][p] + 1) - h0), s2, p, V[s2]["q20"][p]))
            if len(ad) < 10: continue
            sira = float(np.mean([z[3] < d["q20"][k] for z in ad])); kon = []
            for _, s2, p, _ in sorted(ad)[:15]:
                if len(kon) == 5: break
                if (s2, p) not in onb: onb[s2, p] = islem(V[s2], p)
                if onb[s2, p]: kon.append(onb[s2, p])
            if len(kon) < 3: continue
            a, b = np.searchsorted(xu["t"], d["t"][k+1]), np.searchsorted(xu["t"], d["t"][r[2]], "right") - 1; xr = xu["c"][b] / xu["o"][a] - 1 if a < len(xu["t"]) and b >= a else np.nan
            R.append((tf, s, e, d["t"][i], t, d["t"][r[2]] + SN[tf] * 1000, y, d["q20"][k], sira, r[3], r[0], r[1], np.mean([z[0] for z in kon]), np.mean([z[1] for z in kon]), xr)); X.append(kosullar(d, i, y, k, pz, sira))
    return R, X, alinmadi
def kume(T): return (T.t.values // GUN) // np.array([KUME[z] for z in T.dilim])
def kt(x, ha): s = np.bincount(ha, x); se = sqrt((s ** 2).sum()); return float(x.sum() / se) if se > 0 else 0.
def ozet(E):
    if len(E) == 0: return dict(n=0, gecti=False)
    ku = kume(E); _, ha = np.unique(ku, return_inverse=True); D = ((E.net - E.kon) / E.risk).values; a, b = E[E.t < E.t.median()], E[E.t >= E.t.median()]; yil = pd.to_datetime(E.t, unit="ms").dt.year
    o = dict(n=len(E), hisse=int(E.hisse.nunique()), kume=int(ha.max() + 1), kazanan=float((E.net > 0).mean() * 100), net=float(E.net.mean() * 100), ortanca=float(E.net.median() * 100), kon=float(E.kon.mean() * 100), xu=float(E.xu.mean() * 100), t=kt(D, ha), ilk=float(a.net.mean() * 100) if len(a) else 0., son=float(b.net.mean() * 100), fark_ilk=float((a.net - a.kon).mean() * 100) if len(a) else 0., fark_son=float((b.net - b.kon).mean() * 100), en_buyuk_yil_payi=float(yil.value_counts(normalize=True).max()))
    iyi = o["net"] > 0 and o["net"] > o["kon"] and o["ilk"] > 0 and o["son"] > 0; o["gecti"] = bool(iyi and o["n"] >= 60 and o["t"] >= KAPI_T and o["net"] > o["xu"]); o["izle"] = bool(iyi and o["n"] >= 60 and o["t"] >= 1); return o
def ogren(T, X, m):
    en = (1.5, None); ku = kume(T)
    for e in GIR:
        g = np.where(m & (T.giris.values == e))[0]
        if len(g) < 40: continue
        net, D = (T.net / T.risk).values[g], ((T.net - T.kon) / T.risk).values[g]; _, ha = np.unique(ku[g], return_inverse=True); x = X[g]
        def puan(s):
            if s.sum() < 40: return -9
            h = ha[s]; return -9 if len(np.unique(h)) < 12 else min(kt(net[s], h), kt(D[s], h))
        J = range(x.shape[1]); iki = [((a, b), puan(x[:, a] & x[:, b])) for a, b in itertools.combinations(J, 2)]; uc = {tuple(sorted(set(k) | {j})) for k, _ in sorted(iki, key=lambda z: -z[1])[:25] for j in J if j not in k}
        for k, p in [((j,), puan(x[:, j])) for j in J] + iki + [(k, puan(x[:, k].all(1))) for k in uc]:
            if p - .15 * (len(k) - 1) > en[0]: en = (p - .15 * (len(k) - 1), (e, k, round(float(p), 2)))
    return en[1]
def uyan(T, X, r): return (T.giris.values == r[0]) & X[:, list(r[1])].all(1)
def cumle(r): return f"{r[0]}: " + " + ".join(KOSUL[ISIM[j]] for j in r[1]) if r else "yok"
def yuruyen(T, X):
    t0, t1 = T.t.min(), T.t.max(); z = t0 + .4 * (t1 - t0); s = np.zeros(len(T), bool); G = []
    while z < t1:
        r = ogren(T, X, T.bitis.values <= z)
        if r: s |= uyan(T, X, r) & (T.t.values > z) & (T.t.values <= z + 91 * GUN)
        G.append((str(pd.Timestamp(int(z), unit="ms").date()), cumle(r))); z += 91 * GUN
    return ozet(T[s]), G
def etki(T, X):
    g = T.giris.values == "T0"; D = ((T.net - T.kon) / T.risk).values; bol = T.t.min() + .6 * (T.t.max() - T.t.min()); L = []; _, ha = np.unique(kume(T), return_inverse=True)
    for j in range(len(ISIM)):
        a, b = g & X[:, j], g & ~X[:, j]
        if a.sum() < 40 or b.sum() < 40: continue
        v = np.where(a, 1 / a.sum(), 0) * (D - D[a].mean()) - np.where(b, 1 / b.sum(), 0) * (D - D[b].mean()); f = D[a].mean() - D[b].mean(); t = f / sqrt((np.bincount(ha, v) ** 2).sum()); e = T.t.values < bol
        h = [float(D[a & q].mean() - D[b & q].mean()) if (a & q).sum() >= 15 and (b & q).sum() >= 15 else 0. for q in (e, ~e)]; L.append(dict(kosul=ISIM[j], n=int(a.sum()), net_var=float(T.net.values[a].mean() * 100), net_yok=float(T.net.values[b].mean() * 100), t=float(t), ilk=h[0], son=h[1], p=erfc(abs(t) / sqrt(2))))
    L.sort(key=lambda z: z["p"]); q = 1.
    for i in range(len(L) - 1, -1, -1): q = min(q, L[i]["p"] * len(L) / (i + 1)); L[i]["q"] = q
    for z in L: z["dogru"] = bool(z["q"] < .1 and abs(z["t"]) >= 2 and z["ilk"] * z["son"] > 0)
    return L
def aile_p(T, H, B=2000):
    """En büyük t'nin şansla bu kadar çıkma olasılığı: 26 haftalık takvim bloklarının işareti bütün hücrelerde birlikte çevrilir"""
    blok = (T.t.values // GUN) // 182; rng = np.random.default_rng(7); ub, bi = np.unique(blok, return_inverse=True); S = rng.choice([-1., 1.], (B, len(ub))); D = ((T.net - T.kon) / T.risk).values; ku = kume(T); mx = np.full(B, -9.)
    for m in H:
        _, ha = np.unique(ku[m], return_inverse=True); ilk = np.zeros(ha.max() + 1, int); ilk[ha] = bi[m]; s = np.bincount(ha, D[m]); mx = np.maximum(mx, (S[:, ilk] * s).sum(1) / sqrt((s ** 2).sum()))
    return mx
def main():
    if HASH in {z.get("spec_hash") for z in json.load(open(os.path.join(KOK, "elenenler.json"), encoding="utf-8"))["elenenler"]}: raise SystemExit("bu spec elendi, tekrar koşulmaz")
    t0 = time.time(); p = lambda *a: print(*a, flush=True); p("spec", HASH); ham = yukle("1g"); G = {s: hazirla(a, "1g") for s, a in ham.items() if s not in ENDEKS and len(a) >= 60}; pz, gen = piyasa(G, hazirla(ham["XU100"], "1g")); R = []; X = []; O = dict(spec=HASH, genislik=float(gen[-1]), alinamayan={}, A={}, B={}, C={})
    for tf in SN:
        ham = yukle(tf); xu = hazirla(ham["XU100"], tf); V = {s: hazirla(a, tf) for s, a in ham.items() if s not in ENDEKS and len(a) >= 60}; r, x, al = tablo(V, xu, tf, pz); R += r; X += x; O["alinamayan"][tf] = al; p(f"{AD[tf]}: {len(r)} olay, tavanda alınamayan {al} · {(time.time()-t0)/60:.1f} dk")
    T = pd.DataFrame(R, columns=KOL); E0 = T[T.giris == "T0"]; p("turuncu (hisse sayısı):", {tf: (int((E0.dilim == tf).sum()), int(E0[E0.dilim == tf].hisse.nunique())) for tf in SN}); X = np.array(X, bool).reshape(-1, len(ISIM)); T.assign(kosullar=["|".join(np.array(ISIM)[x]) for x in X]).to_csv(os.path.join(CIK, f"olaylar{EK}.csv.gz"), index=False); K = lambda a: X[:, ISIM.index(a)]
    yz = lambda ad, o: p(f"{ad:32s} n={o['n']}" + (f" hisse={o['hisse']} küme={o['kume']} kazanan%{o['kazanan']:.0f} net{o['net']:+.2f} ortanca{o['ortanca']:+.2f} benzer{o['kon']:+.2f} xu{o['xu']:+.2f} t{o['t']:+.2f} ilk/son{o['ilk']:+.1f}/{o['son']:+.1f} enYıl%{o['en_buyuk_yil_payi']*100:.0f} {'GEÇTİ' if o['gecti'] else 'izle' if o['izle'] else ''}" if o["n"] else ""))
    p("\n== A: ana hipotez (T1 + düşük ciro + yeni mum değil)")
    for tf in SN: o = O["A"][tf] = ozet(T[(T.dilim == tf) & (T.giris == "T1") & K("hacim_dusuk") & ~K("yeni_mum")]); yz(AD[tf], o)
    p("\n== B: dilim × giriş"); H = {}
    for tf in SN:
        for e in GIR: m = ((T.dilim == tf) & (T.giris == e)).values; o = O["B"][tf + " " + e] = ozet(T[m]); yz(tf + " " + e, o); H.update({tf + " " + e: m} if o["n"] >= 60 else {})
    if H:
        mx = aile_p(T, H.values())
        for k in H: O["B"][k]["aile_p"] = float((mx >= O["B"][k]["t"]).mean()); O["B"][k]["gecti"] = O["B"][k]["gecti"] and O["B"][k]["aile_p"] < .05
        p("aile p:", {k: O["B"][k]["aile_p"] for k in H})
    p("\n== C: öğrenme")
    for b, L in BANT.items():
        m = T.dilim.isin(L).values
        if m.sum() < 100: p(b, "olay yetersiz", int(m.sum())); continue
        t, x = T[m].reset_index(drop=True), X[m]; o, g = yuruyen(t, x); r = ogren(t, x, np.ones(len(t), bool)); et = etki(t, x); O["C"][b] = dict(sinav=o, secimler=g, simdiki=cumle(r), etki=et); yz(b + " görülmemiş", o); p("  şimdiki:", cumle(r)); [p("   ", *z) for z in g[-6:]]
        for z in et[:12]: p(f"   {'✔' if z['dogru'] else ' '} {z['kosul']:16s} n={z['n']} var/yok {z['net_var']:+.2f}/{z['net_yok']:+.2f} t{z['t']:+.1f} q={z['q']:.2f} ilk/son {z['ilk']:+.2f}/{z['son']:+.2f}")
    json.dump(O, open(os.path.join(CIK, f"sonuc{EK}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); p(f"süre {(time.time()-t0)/60:.1f} dk")
if __name__ == "__main__": main()
