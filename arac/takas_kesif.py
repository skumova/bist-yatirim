"""Ücretsiz yabancı takas / sahiplik verisi var mı? (yalnız okuma, keşif)"""
import json, urllib.request
H = {"User-Agent": "Mozilla/5.0", "X-Requested-With": "XMLHttpRequest"}
def get(u):
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=40).read()
        return r.decode("utf-8", "ignore")
    except Exception as e:
        return f"ERR {e}"
B = "https://www.isyatirim.com.tr/_layouts/15/Isyatirim.Website/Common/Data.aspx/"
t = get(B + "HisseTekil?hisse=ASELS&startdate=15-12-2026&enddate=26-12-2026")
try:
    v = json.loads(t)["value"]; print("HisseTekil alanları:", sorted(v[-1].keys())); print(v[-1])
except Exception: print("HisseTekil:", t[:300])
for ad in ["YabanciOranlari?hisse=ASELS", "YabanciOranlari", "HisseYabanciOran?hisse=ASELS",
           "YabanciPayOrani?hisse=ASELS&startdate=01-12-2026&enddate=26-12-2026"]:
    print(ad, "→", get(B + ad)[:300])
for u in ["https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/yabanci-oranlari.aspx",
          "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/sirket-karti.aspx?hisse=ASELS"]:
    s = get(u); print(u, len(s))
    import re
    for m in set(re.findall(r'Data\.aspx/(\w+)', s)): print("   uç:", m)
    i = s.lower().find("yabanc"); print("   ", s[i-200:i+300].replace("\n", " ") if i > 0 else "-")
