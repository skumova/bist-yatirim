"""KESİŞME taraması (spec_kesisme_v4.json): yalnız 12 saatlik + düşük hacim. Çıktı: sonuc/kesisme/tara.md, tara.csv, defter_12s.csv"""
import os, sys, json, time
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [KOK, os.path.join(KOK, "kesisme")]
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, ogren as K, harita as M
CIK = K.CIK; SPEC = json.load(open(os.path.join(KOK, "kesisme", "spec_kesisme_v4.json"), encoding="utf-8")); KILIT = SPEC["kilit_ms"]
tr = lambda ms: pd.Timestamp(int(ms), unit="ms") + pd.Timedelta(hours=3)
sy = lambda v, b=2: f"{v:.{b}f}".replace(".", ",")
def yz(v, b=1): return ("+" if v >= 0 else "−") + "%" + sy(abs(v), b)
def fy(v): return f"{v:.4g}".replace(".", ",") if v >= 1e-3 else np.format_float_positional(v, precision=4, fractional=False, trim="-").replace(".", ",")
def cek(c, tf):
    k = K.al("klines", dict(symbol=c + "USDT", interval=tf, limit=1000))
    if not k: return None
    a = np.array([(x[0], x[1], x[2], x[3], x[4], x[7]) for x in k], float); a = a[:-1] if a[-1, 0] + M.SN[tf] * 1000 > time.time() * 1000 else a
    return K.hazirla(a) if len(a) >= 60 else None
def yeni_mum(d, i): r = d["h"] - d["l"]; return K.W[-1] * (r[i] - r[max(0, i-20):i].mean()) >= -K.W[0] * (r[i-K.N] - r[i-K.N+1:i].mean())
def tahmin(d):
    """Yeşil evredeki coinde turuncuya kaç mum kaldı: yeni mumların son 20 mum kadar olacağı varsayılır (en çok 14 mum = 7 gün)"""
    r = d["h"] - d["l"]; g = np.r_[r, np.full(14, r[-20:].mean())]; n = len(r)
    return next((j for j in range(1, 15) if g[n + j - K.N:n + j] @ K.W > 0), None)
def main():
    S = K.al("exchangeInfo", {})["symbols"]; canli = {s["baseAsset"] for s in S if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"}; C = K.coinler(); ana = []; bek = []; yak = []; simdi = time.time() * 1000; sn = M.SN["12h"] * 1000
    with ThreadPoolExecutor(12) as ex: V12 = {c: d for c, d in zip(C, ex.map(lambda c: cek(c, "12h"), C)) if d}
    for c, d in V12.items():
        n = len(d["c"]); g = d["q20"][-1] * 2
        if c not in canli or simdi - d["t"][-1] > 3 * sn or g >= 2e6 or n < K.N + 12: continue
        f = d["c"][-1]; m = min(max(3 * d["atr"][-1] / f, .05), .25); r = dict(coin=c, fiyat=f, hacim=g, s20=d["s20"][-1], stop=f * (1 - m), hedef=f * (1 + m), risk=m)
        if d["f"][-1] <= 0:
            j = tahmin(d)
            if j: yak.append(dict(r, durum="yaklaşıyor", kalan=j))
            continue
        O = [x for x in M.olaylar(d) if x[2] == "T0"]
        if not O or n - 1 - O[-1][0] >= 32 or yeni_mum(d, O[-1][0]): continue
        i = O[-1][0]; r["turuncu"] = tr(d["t"][i]).strftime("%d.%m %H:%M"); ust = next((k for k in range(i, min(i + 30, n - 1) + 1) if d["c"][k] > d["s20"][k]), None)
        if ust is None and n - 1 - i < 30: bek.append(dict(r, durum="bekliyor", kalan=30 - (n - 1 - i)))
        elif ust is not None and n - 1 - ust <= 1: ana.append(dict(r, durum="hazır", kalan=0))
    sira = lambda r: (r["hacim"] < 5e5, r["kalan"] if r["durum"] == "yaklaşıyor" else abs(r["fiyat"] / r["s20"] - 1)); ana.sort(key=sira); bek.sort(key=sira); yak.sort(key=lambda r: r["kalan"])
    # canlı defter: kilitten sonraki 12 saatlik sinyaller (koşu atlansa da mumlardan tamamlanır)
    p = os.path.join(CIK, "defter_12s.csv"); DF = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns="coin turuncu karar fiyat net kon risk tepe".split()); yeni = []; son = max(d["t"][-1] for d in V12.values())
    for d in V12.values(): d["bitti"] = d["t"][-1] < son - 3 * K.GUN
    for c, d in V12.items():
        for i, y, e, k in M.olaylar(d):
            if e != "T1" or d["t"][k] + sn <= KILIT or d["q20"][k] * 2 >= 2e6 or yeni_mum(d, i): continue
            q = DF.index[(DF.coin == c) & (DF.karar == d["t"][k] + sn)]
            if len(q) == 0: DF.loc[len(DF)] = [c, d["t"][i], d["t"][k] + sn, d["c"][k], np.nan, np.nan, np.nan, np.nan]; q = [len(DF) - 1]; yeni.append(c)
            r = K.islem(d, k)
            if r and not np.isfinite(DF.loc[q[0], "net"]):
                kon = []; h0 = np.log(d["q20"][k] + 1); ad = []
                for c2, e2 in V12.items():
                    z = int(np.searchsorted(e2["t"], d["t"][k]))
                    if c2 != c and 60 <= z < len(e2["t"]) and e2["t"][z] == d["t"][k]: ad.append((abs(np.log(e2["q20"][z] + 1) - h0), c2, z))
                for _, c2, z in sorted(ad)[:15]:
                    x = K.islem(V12[c2], z)
                    if x and len(kon) < 5: kon.append(x[0])
                if len(kon) >= 3: DF.loc[q[0], ["net", "kon", "risk", "tepe"]] = [r[0], np.mean(kon), min(max(3 * d["atr"][k] / d["o"][k+1], .05), .25), r[1]]
    DF.to_csv(p, index=False); B = DF[DF.net.notna()].astype({z: float for z in ("net", "kon", "risk", "tepe")}); ok = False; ds = f"{len(DF)} sinyal, {len(B)} sonuçlandı (karar için 30 gerekir)"
    if len(B):
        _, ha = np.unique(B.karar.astype("int64").values // (7 * K.GUN), return_inverse=True); t = K.kt(((B.net - B.kon) / B.risk).values, ha); ok = bool(len(B) >= 30 and B.net.mean() > 0 and B.net.mean() > B.kon.mean() and t >= 2); ds += f"; işlem başı {yz(B.net.mean()*100)}, benzer coin {yz(B.kon.mean()*100)}, güven {sy(t, 1)} (gereken 2,0)"
    pd.DataFrame(ana + bek + yak).to_csv(os.path.join(CIK, "tara.csv"), index=False); az = lambda r: " ⚠️ çok ince tahta" if r["hacim"] < 5e5 else ""; h = lambda r: f"{sy(r['hacim']/1e6)}M $"
    Y = [f"# KESİŞME 12 saat — {tr(simdi):%d.%m.%Y %H:%M}", ""]
    if ana:
        r = ana[0]; Y += [f"## 🟢 En uygun coin: {r['coin']}", "", "Bütün şartlar tamam." if ok else "Bütün şartlar tamam, ama kural canlı sınavda: **izle, henüz alım önerisi değil.**", "", f"- **Fiyat:** {fy(r['fiyat'])}", f"- **Stop:** {fy(r['stop'])} (−%{r['risk']*100:.0f})", f"- **İlk hedef:** {fy(r['hedef'])} (+%{r['risk']*100:.0f}); burada yarısı satılır, stop girişe çekilir", f"- **Günlük hacim:** {h(r)}{az(r)}", f"- **Süre:** en çok 45 gün"]
    elif bek:
        r = bek[0]; Y += [f"## 🟡 Şu an hazır coin yok. En yakın aday: {r['coin']}", "", f"**{fy(r['s20'])} üstünde 12 saatlik kapanış gelirse şartlar tamamlanır.** Şu an {fy(r['fiyat'])}, yani %{sy(abs(r['s20']/r['fiyat']-1)*100, 1)} uzakta. Günlük hacim {h(r)}{az(r)}."]
    else: Y += ["## ⚪ Şu an uygun coin yok", "", "Beklemek de bir karardır; şart oluşunca e-posta gelir."]
    Y += ["", "## Bütün adaylar", ""]
    if ana + bek + yak:
        Y += ["| | Coin | Turuncu geldi mi | 20'lik ortalamanın üstünde mi | Düşük hacim | Ne bekleniyor |", "|---|---|---|---|---|---|"]
        for r in ana: Y.append(f"| 🟢 | **{r['coin']}** | ✅ {r['turuncu']} | ✅ | ✅ {h(r)}{az(r)} | Hazır · stop {fy(r['stop'])} · hedef {fy(r['hedef'])} |")
        for r in bek: Y.append(f"| 🟡 | **{r['coin']}** | ✅ {r['turuncu']} | ❌ | ✅ {h(r)}{az(r)} | {fy(r['s20'])} üstünde kapanış ({r['kalan']} mum içinde) |")
        for r in yak: Y.append(f"| ⚪ | {r['coin']} | ❌ tahminen {sy(r['kalan']/2, 1)} gün | {'✅' if r['fiyat'] > r['s20'] else '❌'} | ✅ {h(r)}{az(r)} | Turuncu etiket |")
    else: Y.append("Aday yok.")
    A = DF[DF.net.isna()]
    if len(A): Y += ["", "## Takipteki sinyaller", "", "| Coin | Sinyal | Sinyal fiyatı | Şimdi | Değişim |", "|---|---|---|---|---|"] + [f"| {x.coin} | {tr(x.karar):%d.%m %H:%M} | {fy(x.fiyat)} | {fy(V12[x.coin]['c'][-1])} | {yz((V12[x.coin]['c'][-1]/x.fiyat-1)*100)} |" for x in A.itertuples() if x.coin in V12]
    Y += ["", f"**Canlı sınav:** {ds}.", "", "**Renkler:** 🟢 şartlar tamam · 🟡 turuncu geldi, fiyat bekleniyor · ⚪ turuncu yaklaşıyor", "", "_Geçmişte bu kural 269 işlemin %70'inde kazandırdı (işlem başı +%5,2; benzer coin +%1,2). Yatırım tavsiyesi değildir._"]
    open(os.path.join(CIK, "tara.md"), "w", encoding="utf-8").write("\n".join(Y)); print("\n".join(Y))
    pazar = pd.Timestamp(simdi, unit="ms", tz="Europe/Istanbul").weekday() == 6 and pd.Timestamp(simdi, unit="ms", tz="Europe/Istanbul").hour >= 12
    if yeni or pazar: open(os.path.join(KOK, "baslik.txt"), "w", encoding="utf-8").write("KESİŞME 12 saat — " + ("yeni sinyal: " + ", ".join(yeni) + " (izle)" if yeni and not ok else "yeni sinyal: " + ", ".join(yeni) if yeni else "haftalık durum"))
if __name__ == "__main__": main()
