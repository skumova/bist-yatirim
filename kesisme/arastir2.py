"""BIST KESİŞME v2 — mum boyu yüzdeyle (spec_kesisme_bist_v2.json). v1 kodunun aynısı; yalnız ölçü ve t eşiği farklı."""
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arastir as A
A.YUZDE, A.KAPI_T, A.EK = True, 2.7, "_v2"; A.SPEC = os.path.join(A.KOK, "kesisme", "spec_kesisme_bist_v2.json"); A.HASH = hashlib.sha256(open(A.SPEC, "rb").read()).hexdigest()[:12]
if __name__ == "__main__": A.main()
