import sys, os; sys.path.insert(0, os.getcwd())
import pandas as pd, bist_karne as KR, varyant as V
from bist_veri import veri_getir
from bist_alim import _yarim_bari_at, rapor
veri = _yarim_bari_at(veri_getir())
t = max(d.index[-1] for d in veri.values() if len(d))
md = rapor(veri, defter=False)
V.kaydet(veri, t)
xu = KR.xu100_indir()
df = pd.read_csv(V.DEFTER); print(df.head(25).to_string())
eks = [h for h in df["hisse"].unique() if h not in veri]; print("eksik:", eks)
f = {**veri, **KR._indir(eks)}
for h in eks[:3]: print(h, f.get(h).tail(2) if h in f else None)
s = V.sonuclar(f, xu); print(s.to_string() if len(s) else "boş")
