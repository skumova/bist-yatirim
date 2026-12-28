import sys, os; sys.path.insert(0, os.getcwd())
import pandas as pd, bist_karne as KR, varyant as V
from bist_veri import veri_getir
from bist_alim import _yarim_bari_at
veri = _yarim_bari_at(veri_getir())
t = max(d.index[-1] for d in veri.values() if len(d))
print("son bar:", t)
V.kaydet(veri, t)
xu = KR.xu100_indir()
print("XU tail", xu.tail(2))
s = V.sonuclar(veri, xu)
print(s[s["varyant"] == "P_hemen"].to_string())
for h in s[s["varyant"] == "P_hemen"]["hisse"].head(10):
    print(h, veri[h].tail(3) if h in veri else "VERİDE YOK")
