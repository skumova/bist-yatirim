"""KESİŞME öğrenen sistem (spec_kesisme_v2.json). Çalıştır: python kesisme/ogren.py · Çıktı: sonuc/kesisme/"""
import os, sys, json, time, hashlib, threading, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, KOK)
CIK = os.environ.get("KESISME_CIKTI", os.path.join(KOK, "sonuc", "kesisme")); os.makedirs(CIK, exist_ok=True)
HASH = hashlib.sha256(open(os.path.join(KOK, "kesisme", "spec_kesisme_v2.json"), "rb").read()).hexdigest()[:12]
API = "https://data-api.binance.vision/api/v3/"
DILIM = {"1d": ("2020-01-01", 86400), "4h": ("2022-01-01", 14400), "1h": ("2024-01-01", 3600)}
AD = {"1d": "Günlük", "4h": "4 saatlik", "1h": "1 saatlik"}
STABIL = set("USDC FDUSD TUSD BUSD USDP DAI EUR GBP AUD TRY BRL USD1 USDE XUSD BFUSD USTC UST PAX SUSD EURI AEUR RLUSD PAXG XAUT WBTC WBETH BNSOL USDS U".split())
N, MAL, UFUK, BEKLE, ISIN = 300, .0025, 90, 30, 10
GUN = 86400000; ADIM = 91 * GUN
KILIT, SON = threading.Lock(), [0.0]; O = threading.local()

def al(yol, p):
    if not hasattr(O, "s"): O.s = requests.Session()
    for d in range(8):
        with KILIT:
            b = SON[0] + .024 - time.time()
            if b > 0: time.sleep(b)
            SON[0] = time.time()
        try: r = O.s.get(API + yol, params=p, timeout=30)
        except requests.RequestException: time.sleep(2 + 2 * d); continue
        if r.status_code in (418, 429): time.sleep(int(r.headers.get("Retry-After", 20)) + 1); continue
        if r.status_code == 400: return None
        if r.ok: return r.json()
        time.sleep(2 + 2 * d)
    raise RuntimeError("veri alınamadı: %s %s" % (yol, p))

def coinler():
    S = al("exchangeInfo", {})["symbols"]
    return sorted({s["baseAsset"] for s in S if s["quoteAsset"] == "USDT" and s["baseAsset"] not in STABIL and not (len(s["baseAsset"]) > 4 and s["baseAsset"].endswith(("UP", "DOWN", "BULL", "BEAR")) and s["baseAsset"] != "JUP")})

def mumlar(c, tf):
    bas, sn = DILIM[tf]; t = int(pd.Timestamp(bas).timestamp() * 1000); L = []
    while True:
        k = al("klines", dict(symbol=c + "USDT", interval=tf, startTime=t, limit=1000))
        if not k: break
        L += [(x[0], x[1], x[2], x[3], x[4], x[7]) for x in k]
        if len(k) < 1000: break
        t = k[-1][0] + 1
    if len(L) < 60: return None
    a = np.array(L, float)
    return a[:-1] if a[-1, 0] + sn * 1000 > time.time() * 1000 else a     # açık mum atılır

_x = np.arange(N); W = 1 / N + (N - 1 - _x.mean()) * (_x - _x.mean()) / ((_x - _x.mean()) ** 2).sum()
def ort(v, k): return pd.Series(v).rolling(k).mean().values
def hazirla(a):
    t, o, h, l, c, q = a.T; n = len(c); f = np.full(n, np.nan); lrc = np.full(n, np.nan)
    if n >= N: f[N-1:] = np.correlate(h - l, W, "valid"); lrc[N-1:] = np.correlate(c, W, "valid")
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return dict(t=t.astype("int64"), o=o, h=h, l=l, c=c, q=q, f=f, lrc=lrc, s20=ort(c, 20), s50=ort(c, 50), atr=ort(tr, 14), q20=ort(q, 20))

def olaylar(d):
    """(turuncu i, yeşil süresi, giriş türü, karar mumu)"""
    f, ust, ev, y = d["f"], d["c"] > d["s20"], [], 0
    for i in range(N, len(f)):
        if f[i] <= 0: y += 1; continue
        if f[i-1] <= 0 and i >= N - 1 + ISIN:
            ev.append((i, y, "E0", i))
            for k in range(i, min(i + BEKLE, len(f) - 1) + 1):
                if not f[k] > 0: break
                if ust[k]: ev.append((i, y, "E1", k)); break
        y = 0
    return ev

def islem(d, i):
    """i kapanınca i+1 açılışında alım → (net, en yüksek artış, kapanış mumu) · sonucu belli değilse None"""
    n = len(d["c"])
    if i + 1 >= n: return None
    E, A = d["o"][i+1], d["atr"][i]
    if not (E > 0 and A > 0): return None
    son = min(n, i + 1 + UFUK); m = min(max(3 * A / E, .05), .25); st, tp = E * (1 - m), E * (1 + m); yari = False; g = 0.; z = E
    for k in range(i + 1, son):
        o, h, l, c = d["o"][k], d["h"][k], d["l"][k], d["c"][k]
        if l <= st: x = min(o, st); break                                # aynı mumda stop ve hedef varsa stop
        if not yari and h >= tp: yari = True; g = .5 * (max(tp, o) / E - 1); st = max(st, E)
        z = max(z, c)
        if yari: st = max(st, z - 3 * A)
    else:
        if i + 1 + UFUK > n and not d["bitti"]: return None
        x, k = c, son - 1
    return g + (.5 if yari else 1.) * (x / E - 1) - 2 * MAL, d["h"][i+1:son].max() / E - 1, k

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

KOSUL = {  # makine adı: sade Türkçe
 "yesil_uzun": "yeşil evre en az 20 mum sürmüş", "yesil_kisa": "yeşil evre 5 mumdan kısa", "eski_pump": "turuncu, eski büyük mumun hesaptan çıkmasıyla gelmiş", "yeni_mum": "turuncu, yeni bir büyük mumla gelmiş",
 "mum_yesil": "karar mumu yeşil", "guclu_govde": "güçlü gövdeli yeşil mum", "alt_fitil": "uzun alt fitil (dipten alıcı)", "ust_fitil_yok": "üst fitil kısa", "yutan": "yutan yeşil mum", "buyuk_mum": "mum normalden büyük", "uc_yesil": "son 3 mumun hepsi yükselmiş",
 "kirilim": "son 20 mumun tepesi kırılmış", "yukselen_dip": "dipler yükseliyor", "cift_dip": "çift dip", "supurme": "dip süpürülüp geri alınmış", "sikisma": "fiyat dar bantta sıkışmış", "dip_bolgesi": "fiyat 50 mumluk aralığın alt üçte birinde", "tepe_bolgesi": "fiyat 50 mumluk aralığın üst üçte birinde",
 "ust20": "fiyat 20'lik ortalamanın üstünde", "ust50": "fiyat 50'lik ortalamanın üstünde", "trend": "20'lik ortalama 50'liğin üstünde", "silver": "Silver Cross son 10 mumda gelmiş", "sar_alt": "SAR fiyatın altında", "yavas_sar_alt": "yavaş SAR fiyatın altında", "tsi_arti": "TSI sıfırın üstünde", "tsi_donus": "TSI eksiden yukarı dönüyor", "ust_lrc": "fiyat LRC çizgisinin üstünde", "lrc_yukari": "LRC çizgisi yukarı eğimli",
 "hacim_artis": "hacim ortalamanın en az 2 katı", "hacim_dusuk": "günlük hacim 2 milyon $ altında", "hacim_sakin": "hacim kurumuş (ortalamanın yarısından az)",
 "piyasa_genis": "coinlerin yarısından fazlası 50 günlük ortalamasının üstünde", "piyasa_dipte": "coinlerin %25'inden azı 50 günlük ortalamasının üstünde", "piyasa_iyilesiyor": "yükselen coin oranı bir haftada artmış", "btc_ust50": "BTC 50 günlük ortalamasının üstünde", "btc_ust200": "BTC 200 günlük ortalamasının üstünde", "btc_hafta_arti": "BTC son 7 günde artıda"}
ISIM = list(KOSUL)

def kosullar(d, i, y, k, tf, pz):
    a = max(0, k - 299); o, h, l, c, q = (d[z][a:k+1] for z in "ohlcq"); sn = DILIM[tf][1]; R = h[-1] - l[-1]; A = d["atr"][k]
    ust = h[-1] - max(o[-1], c[-1]); alt = min(o[-1], c[-1]) - l[-1]; g = c[-1] > o[-1]
    r = d["h"] - d["l"]; yeni = W[-1] * (r[i] - r[max(0, i-20):i].mean()); eski = -W[0] * (r[i-N] - r[i-N+1:i].mean())      # farktaki artışa kim katkı verdi (W[0]<0)
    b = pd.Series(c[-120:]); bw = (b.rolling(20).std() / b.rolling(20).mean()).values; hi, lo = h[-50:].max(), l[-50:].min(); yer = (c[-1] - lo) / (hi - lo) if hi > lo else .5
    s20, s50 = d["s20"], d["s50"]; kz = s20[k-10:k+1] > s50[k-10:k+1]
    v = np.array([np.corrcoef(np.arange(6), c[j-6:j])[0, 1] if np.ptp(c[j-6:j]) > 0 else 0. for j in range(len(c) - 40, len(c) + 1)]); ts = pd.Series(v).ewm(span=9, adjust=False).mean().values
    d1, d2 = l[-8:].min(), l[-35:-10].min(); sq = d["q20"][k-1]
    p = pz(d["t"][k] + sn * 1000)
    D = dict(yesil_uzun=y >= 20, yesil_kisa=y < 5, eski_pump=eski > yeni, yeni_mum=yeni >= eski, mum_yesil=g, guclu_govde=g and c[-1] - o[-1] >= .6 * R, alt_fitil=R > 0 and alt >= .5 * R, ust_fitil_yok=ust <= .15 * R,
      yutan=g and c[-2] < o[-2] and c[-1] >= o[-2] and o[-1] <= c[-2], buyuk_mum=R >= 1.5 * A, uc_yesil=c[-1] > c[-2] > c[-3] > c[-4], kirilim=c[-1] > h[-21:-1].max(), yukselen_dip=l[-10:].min() > l[-30:-10].min(),
      cift_dip=abs(d1 / d2 - 1) < .03 and h[-25:].max() > 1.08 * d1 and c[-1] > 1.02 * d1, supurme=l[-3:].min() < l[-23:-3].min() < c[-1], sikisma=bw[-1] <= np.nanquantile(bw, .25), dip_bolgesi=yer < 1/3, tepe_bolgesi=yer > 2/3,
      ust20=c[-1] > s20[k], ust50=c[-1] > s50[k], trend=s20[k] > s50[k], silver=bool(kz[-1] and not kz.all()), sar_alt=sar(h, l, .02, .2), yavas_sar_alt=sar(h, l, .01, .1), tsi_arti=ts[-1] > 0, tsi_donus=ts[-1] < 0 and ts[-1] > ts[-2],
      ust_lrc=c[-1] > d["lrc"][k], lrc_yukari=d["lrc"][k] > d["lrc"][k-5], hacim_artis=q[-1] >= 2 * sq, hacim_dusuk=d["q20"][k] * 86400 / sn < 2e6, hacim_sakin=q[-1] < .5 * sq, **p)
    return [bool(D[z]) for z in ISIM]

def piyasa(V):
    t = np.arange(min(d["t"][0] for d in V.values()), max(d["t"][-1] for d in V.values()) + 1, GUN); say = np.zeros(len(t)); top = np.zeros(len(t))
    for d in V.values():
        i = ((d["t"] - t[0]) // GUN).astype(int); g = np.isfinite(d["s50"]); np.add.at(top, i[g], 1); np.add.at(say, i[g], d["c"][g] > d["s50"][g])
    gen = np.where(top >= 10, say / np.maximum(top, 1), np.nan); b = V["BTC"]; bi = pd.DataFrame(dict(c=b["c"], s50=b["s50"], s200=ort(b["c"], 200)), index=b["t"]).reindex(t)
    c, s50, s200 = bi.c.values, bi.s50.values, bi.s200.values
    def pz(z):                                                             # z anında KAPANMIŞ son günlük mum
        j = min((z - t[0]) // GUN - 1, len(t) - 1)
        if j < 8: return dict.fromkeys(ISIM[-6:], False)
        return dict(piyasa_genis=gen[j] > .5, piyasa_dipte=gen[j] < .25, piyasa_iyilesiyor=gen[j] > gen[j-7], btc_ust50=c[j] > s50[j], btc_ust200=c[j] > s200[j], btc_hafta_arti=c[j] > c[j-7])
    return pz, gen[-1]

def tablo(V, tf, pz):
    sn = DILIM[tf][1] * 1000; simdi = max(d["t"][-1] for d in V.values()); isim = sorted(V); R = []; X = []
    for d in V.values(): d["bitti"] = d["t"][-1] < simdi - 3 * sn
    bas = np.array([V[c]["t"][0] for c in isim]); onb = {}
    for c in isim:
        d = V[c]
        for i, y, e, k in olaylar(d):
            r = islem(d, k); t = d["t"][k]; kon = []; bit = np.nan
            if r:
                h0 = np.log(d["q20"][k] + 1); ad = []
                for z, c2 in enumerate(isim):
                    if c2 == c or bas[z] > t - 60 * sn: continue
                    e2 = V[c2]; p = int((t - e2["t"][0]) // sn)
                    if p >= len(e2["t"]) or e2["t"][p] != t:
                        p = int(np.searchsorted(e2["t"], t))
                        if p < 60 or p >= len(e2["t"]) or e2["t"][p] != t: continue
                    ad.append((abs(np.log(e2["q20"][p] + 1) - h0), c2, p))
                for _, c2, p in sorted(ad)[:15]:
                    if len(kon) == 5: break
                    if (c2, p) not in onb: onb[c2, p] = islem(V[c2], p)
                    if onb[c2, p]: kon.append(onb[c2, p])
                bit = d["t"][r[2]] + sn
            ok = bool(r) and len(kon) >= 3
            R.append((c, d["t"][i], t, t + sn, e, y, d["c"][k], d["atr"][k], ok, r[0] if ok else np.nan, r[1] if ok else np.nan, np.mean([x[0] for x in kon]) if ok else np.nan, np.mean([x[1] for x in kon]) if ok else np.nan, bit)); X.append(kosullar(d, i, y, k, tf, pz))
    T = pd.DataFrame(R, columns="coin turuncu t karar giris yesil fiyat atr ok net tepe kon ktepe bitis".split()); return T, np.array(X, bool).reshape(-1, len(ISIM))

def kt(x, ha):                                                             # haftalık kümelenmiş t
    s = np.bincount(ha, x); se = np.sqrt((s ** 2).sum()); return x.sum() / se if se > 0 else 0.
def ogren(T, X, m):
    """m: öğrenmede kullanılabilecek satırlar. En iyi (giriş, koşullar) veya None."""
    en = (1.5, None)
    for e in ("E0", "E1"):
        g = np.where(m & (T.giris.values == e))[0]
        if len(g) < 40: continue
        net, D = T.net.values[g], (T.net - T.kon).values[g]; _, ha = np.unique(T.t.values[g] // (7 * GUN), return_inverse=True); x = X[g]
        def puan(s):
            if s.sum() < 40: return -9
            h = ha[s]
            return -9 if len(np.unique(h)) < 12 else min(kt(net[s], h), kt(D[s], h))
        tek = [((j,), puan(x[:, j])) for j in range(x.shape[1])]; iki = [((a, b), puan(x[:, a] & x[:, b])) for a, b in itertools.combinations(range(x.shape[1]), 2)]
        uc = {tuple(sorted(set(k) | {j})) for k, p in sorted(iki, key=lambda z: -z[1])[:25] for j in range(x.shape[1]) if j not in k}
        for k, p in tek + iki + [(k, puan(x[:, k].all(1))) for k in uc]:
            if p > en[0] + .15 * (len(k) - 1): en = (p - .15 * (len(k) - 1), dict(giris=e, kosul=[ISIM[j] for j in k], puan=round(float(p), 2)))   # sade kural tercih edilir
    return en[1]
def uyan(T, X, r): return (T.giris.values == r["giris"]) & X[:, [ISIM.index(k) for k in r["kosul"]]].all(1)
def olc(E):
    if len(E) == 0: return dict(n=0)
    _, ha = np.unique(E.t.values // (7 * GUN), return_inverse=True); D = (E.net - E.kon).values
    return dict(n=len(E), hafta=int(ha.max() + 1), kazanan=float((E.net > 0).mean() * 100), net=float(E.net.mean() * 100), rastgele=float(E.kon.mean() * 100), fark=float(D.mean() * 100), t=float(kt(D, ha)), yuzde30=float((E.tepe >= .3).mean() * 100), r30=float((E.ktepe >= .3).mean() * 100))
def yuruyen(T, X):
    ok = T.ok.values; t0, t1 = T.t.min(), T.t.max(); z = t0 + .4 * (t1 - t0); s = np.zeros(len(T), bool); K = []
    while z < t1:
        r = ogren(T, X, ok & (T.bitis.values <= z))                         # yalnız z'ye kadar SONUÇLANMIŞ olaylar
        if r: s |= ok & uyan(T, X, r) & (T.karar.values > z) & (T.karar.values <= z + ADIM)
        K.append((str(pd.Timestamp(int(z), unit="ms").date()), r)); z += ADIM
    E = T[s]; o = olc(E); o["gecti"] = False
    if o["n"]:
        o1, o2 = (E[E.t < E.t.median()], E[E.t >= E.t.median()])
        o["gecti"] = bool(o["n"] >= 60 and o["net"] > 0 and o["fark"] > 0 and o["t"] >= 2.4 and len(o1) and o1.net.mean() > 0 and o2.net.mean() > 0)
    return o, K

def cumle(r): return ("Turuncu mumu kapandığında" if r["giris"] == "E0" else "Turuncudan sonra (en çok 30 mum) 20'lik ortalamanın üstünde ilk kapanışta") + ", şu şartlar birlikteyse: " + "; ".join(KOSUL[k] for k in r["kosul"])
def oku(ad, bos):
    y = os.path.join(CIK, ad); return json.load(open(y, encoding="utf-8")) if os.path.exists(y) else bos

def main():
    from elenen_kontrol import kontrol; kontrol(HASH, "KESISME-OGREN-v2")
    t0 = time.time(); simdi = int(t0 * 1000); pazar = pd.Timestamp(simdi, unit="ms", tz="Europe/Istanbul").weekday() == 6
    J = oku("ogren_kural.json", {}); 
    if J.get("spec") != HASH: J = dict(spec=HASH, dilim={})
    dy = os.path.join(CIK, "ogren_defter.csv"); DF = pd.read_csv(dy) if os.path.exists(dy) else pd.DataFrame(columns="dilim coin turuncu karar kural kilit fiyat net kon tepe".split())
    C = coinler(); C = C[:int(os.environ["KESISME_AZ"])] if os.environ.get("KESISME_AZ") else C; assert "BTC" in C or "KESISME_AZ" in os.environ
    pz = gen = None; ozet = []; izle = []; degisti = []; yeniden = pazar or bool(os.environ.get("KESISME_OGREN"))
    for tf in DILIM:
        with ThreadPoolExecutor(12) as ex: V = {c: hazirla(a) for c, a in zip(C, ex.map(lambda c: mumlar(c, tf), C)) if a is not None}
        if tf == "1d": pz, gen = piyasa(V)
        T, X = tablo(V, tf, pz); del V; k = J["dilim"].setdefault(tf, {}); print(f"{AD[tf]}: {len(T)} olay · {(time.time()-t0)/60:.1f} dk", flush=True)
        if len(T) == 0: continue
        if k.get("durum") != "KANITLANDI" and (yeniden or "sinav" not in k):
            k["sinav"], G = yuruyen(T, X); k["gecmis_secimler"] = G; k["taslak"] = olc(T[T.ok & uyan(T, X, dict(giris="E1", kosul=["piyasa_genis"]))]); k["hepsi"] = olc(T[T.ok & (T.giris == "E0")])
            r = ogren(T, X, T.ok.values); es = k.get("kural")
            if (r or {}).get("kosul") != (es or {}).get("kosul") or (r or {}).get("giris") != (es or {}).get("giris"): k["kural"] = r; k["kilit"] = simdi; degisti.append(AD[tf])
            et = []; g = T.ok.values & (T.giris.values == "E0"); D = (T.net - T.kon).values; _, ha = np.unique(T.t.values // (7 * GUN), return_inverse=True)
            for j, ad in enumerate(ISIM):
                a = g & X[:, j]
                if a.sum() >= 40: et.append((ad, int(a.sum()), round(float(T.net.values[a].mean() * 100), 2), round(float(D[a].mean() * 100), 2), round(float(kt(D[a], ha[a])), 2)))
            k["etki"] = sorted(et, key=lambda z: -z[4])
        if k.get("kural"):
            r = k["kural"]; u = uyan(T, X, r); ka = cumle(r)
            for x in T[u & (T.karar.values > k["kilit"])].itertuples():
                if not ((DF.dilim == tf) & (DF.coin == x.coin) & (DF.karar == x.karar)).any(): DF.loc[len(DF)] = [tf, x.coin, x.turuncu, x.karar, ka, k["kilit"], x.fiyat, np.nan, np.nan, np.nan]
            for x in T[u & (T.karar.values > simdi - 3 * DILIM[tf][1] * 1000)].itertuples(): izle.append((AD[tf], x.coin, x.fiyat))
        S = {(x.coin, x.karar): x for x in T[T.ok].itertuples()}
        for i in DF.index[(DF.dilim == tf) & DF.net.isna()]:
            x = S.get((DF.coin[i], DF.karar[i]))
            if x is not None: DF.loc[i, ["net", "kon", "tepe"]] = [x.net, x.kon, x.tepe]
        L = DF[(DF.dilim == tf) & DF.net.notna()].astype(dict(net=float, kon=float, tepe=float)); L = L.assign(t=L.karar.astype("int64"), ktepe=np.nan); k["ileri"] = olc(L); f = k["ileri"]
        gi = f["n"] >= 30 and f["net"] > 0 and f["fark"] > 0 and f["t"] >= 2; ge = k["sinav"]["gecti"]
        k["durum"] = "KANITLANDI" if k.get("durum") == "KANITLANDI" or (gi and ge) else "GEÇMİŞ SINAVI GEÇTİ, CANLI SINAVDA" if ge else "ÖĞRENİYOR"; k["acik"] = int(((DF.dilim == tf) & DF.net.isna()).sum()); ozet.append((tf, k))
    DF.to_csv(dy, index=False); json.dump(J, open(os.path.join(CIK, "ogren_kural.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    p = lambda v: f"%{v:+.2f}".replace(".", ","); Y = [f"# KESİŞME öğrenen sistem — {pd.Timestamp(simdi, unit='ms', tz='Europe/Istanbul'):%d.%m.%Y %H:%M}", "", f"Piyasa: coinlerin %{gen*100:.0f}'i 50 günlük ortalamasının üstünde.", ""]
    kan = [tf for tf, k in ozet if k["durum"] == "KANITLANDI"]
    Y += ["**" + ("Kanıtlanan dilim: " + ", ".join(AD[t] for t in kan) if kan else "Henüz kanıtlanan şart yok. Aşağıdakiler alım önerisi değildir.") + "**", ""]
    for tf, k in ozet:
        s, f, r = k["sinav"], k["ileri"], k.get("kural"); Y += [f"## {AD[tf]} — {k['durum']}", "", "- **Şu anki en iyi şart:** " + (cumle(r) if r else "yeterince güçlü bir şart bulunamadı; sinyal verilmiyor") + "."]
        Y.append(f"- **Görmediği geçmiş dönemlerde:** {s['n']} işlem, kazanan %{s['kazanan']:.0f}, işlem başı {p(s['net'])}; aynı anda benzer coin {p(s['rastgele'])}; güven {s['t']:.1f} (gereken 2,4)." if s["n"] else "- **Görmediği geçmiş dönemlerde:** işlem yok.")
        Y.append(f"- **Canlı sınav:** {f['n']} sonuçlandı" + (f", işlem başı {p(f['net'])}, benzer coin {p(f['rastgele'])}" if f["n"] else "") + f", {k['acik']} açık (gereken 30).")
        g = k["taslak"]; h = k["hepsi"]
        if g["n"]: Y.append(f"- Karşılaştırma: şartsız her turuncu {p(h['net'])} ({h['n']}); piyasa genişken 20'lik üstünde kapanış {p(g['net'])}, benzer coin {p(g['rastgele'])} ({g['n']}).")
        iyi = [KOSUL[a[0]] for a in k["etki"] if a[4] >= 2][:4]; kotu = [KOSUL[a[0]] for a in k["etki"][::-1] if a[4] <= -2][:4]
        Y += ["- Turuncuya tek başına katkısı belirgin olanlar: " + (", ".join(iyi) or "yok") + ".", "- Turuncuyu belirgin biçimde bozanlar: " + (", ".join(kotu) or "yok") + ".", ""]
    Y += ["## İzlenenler (şarta son 3 mumda uyan)", ""] + ([f"- {a} · {c} · {q:g}" for a, c, q in izle] or ["- yok"]) + ["", "_Yatırım tavsiyesi değildir. Otomatik işlem yapılmaz._"]
    open(os.path.join(CIK, "ogren_rapor.md"), "w", encoding="utf-8").write("\n".join(Y)); print("\n".join(Y)); print(f"süre {(time.time()-t0)/60:.1f} dk")
    if pazar or degisti or os.environ.get("KESISME_OGREN"): open(os.path.join(KOK, "baslik.txt"), "w", encoding="utf-8").write("KESİŞME öğrenen sistem — " + (("kanıtlandı: " + ", ".join(AD[t] for t in kan)) if kan else "haftalık durum"))
if __name__ == "__main__": main()
