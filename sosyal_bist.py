"""BIST haber/sosyal toplayıcı (ileriye dönük). Google Haberler RSS başlıklarında geçen BIST hisse kodlarını
data/sosyal/bist_haber.csv'ye ekler. Kurallar spec_sosyal_bist.json'da kilitli (karar 2027-02-28)."""
import hashlib
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests

OUT = "data/sosyal"; os.makedirs(OUT, exist_ok=True)
SP_HASH = hashlib.sha256(open("spec_sosyal_bist.json", "rb").read()).hexdigest()[:12]
SORGULAR = ["borsa istanbul hisse", "hisse tavan", "bedelsiz sermaye artırımı", "pay geri alım", "BIST hisse"]
UA = {"User-Agent": "Mozilla/5.0 (bist-yatirim sosyal toplayıcı)"}
SIMDI = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M")


def kodlar() -> set[str]:
    yol = f"{OUT}/bist_kodlar.csv"
    if os.path.exists(yol):
        return set(pd.read_csv(yol)["kod"])
    try:
        from kap_client import Kap  # noqa: PLC0415
        with Kap() as k:
            K = sorted({t.strip() for c in k.fetch_companies() if c.ticker for t in c.ticker.split(",") if t.strip()})
        pd.DataFrame({"kod": K}).to_csv(yol, index=False); return set(K)
    except Exception as e:  # noqa: BLE001
        print("kod listesi alınamadı:", e); return set()


def topla() -> list[dict]:
    K = kodlar(); sat, gorulen = [], set()
    for q in SORGULAR:
        try:
            r = requests.get("https://news.google.com/rss/search", params={"q": q, "hl": "tr", "gl": "TR", "ceid": "TR:tr"}, headers=UA, timeout=30)
            r.raise_for_status()
            for it in ET.fromstring(r.content).iter("item"):
                baslik, link = it.findtext("title") or "", it.findtext("link") or ""
                if link in gorulen:
                    continue
                gorulen.add(link)
                for kod in set(re.findall(r"\b[A-ZÇĞİÖŞÜ]{4,6}\b", baslik)) & K:
                    sat.append({"zaman_utc": SIMDI, "kod": kod, "yayin": it.findtext("pubDate"), "baslik": baslik[:200], "sorgu": q, "spec": SP_HASH})
        except Exception as e:  # noqa: BLE001
            print(f"RSS '{q}' alınamadı: {e}")
    return sat


if __name__ == "__main__":
    s = topla()
    if s:
        yol = f"{OUT}/bist_haber.csv"; pd.DataFrame(s).to_csv(yol, mode="a", header=not os.path.exists(yol), index=False)
    print("yeni satır:", len(s))
