# ⛔ ELENENLER (BIST) — tekrar denenmeyecek stratejiler

Dürüst testte (ön-kayıtlı, maliyetli, rastgele girişe/permütasyona karşı) başarısız olanlar. Repodaki kodları silindi (git geçmişinde duruyor).

**Kural:** Aynı fikrin değiştirilmiş hâli ancak buradaki neden okunduktan, yeni ön-kayıt yazıldıktan ve Sertan onay verdikten sonra denenir.

| Tarih | Strateji | Neden elendi |
|---|---|---|
| 2026-12-11 | Sabah alım setup'ı: SUPURME (likidite süpürme + geri alım) | 604 hisse · 5 yıl · 300 permütasyon: p=0,82; ort. 0,078R < rastgele gün 0,116R. |
| 2026-12-11 | Sabah alım setup'ı: OTE_FVG (BOS → Fibonacci OTE + FVG) | p=1,0; ort. −0,021R < rastgele 0,070R. |
| 2026-12-11 | Sabah alım setup'ı: BANKER (dövülmüş + CMF>0, 1·ATR stop) | p=0,69; ort. 0,000R < rastgele 0,052R. (Colab'daki DERİN_DEĞER+BANKER konviksiyon sinyali ayrı; bu, sabah listesi uyarlaması.) |
| 2026-12-23 | Lab ilk-10 portföyü (her 10 günde yeniden dengelenen, nakitsiz) | Walk-forward 2024-04 → 2026-11: yıllık −%1,4 (kıyas −%11,3), fazla getiri t=0,98, iki yarıda tutarsız. Sıralama gücü var ama tek başına kazanç sistemi değil. |
| 2026-07-14 | VOLTRAN (Donchian sıkışma + RSI/MFI) | Colab: t=1,02, yarılar tutarsız. |
| 2026-07-14 | OMURGA (kanıtlı bileşenlerin bileşik kapısı) | Colab: excess −0,28pp, t=−0,64. |
| 2026-07-14 | YUKSEK52_YAKINLIK | Colab: t=1,66, kapı geçilemedi. |
| 2026-07-14 | IBS_DONUS | Colab: excess negatif, t=−1,47. |
| 2026-07-17 | SGZ (sektör-göreli 10g mean-reversion) | Colab: anlamlı NEGATİF (t −2,6 / −3,3). |
| 2026-07-07 | KIRILIM (+ 2026-07-07'de elenen 11 sinyal) | Colab dürüst backtest: rastgele girişten iyi değil. |
| 2026-12-23 | OLAY-KAP-v1: Bedelsiz sermaye artırımı (spec 17c5cd50ff86) | KAP olay testi: 2021–2026, 489 olay, 10 gün: net %−2,25, piyasaya göre %−3,72, t −6,4 (anlamlı NEGATİF). |
| 2026-12-23 | OLAY-KAP-v1: Pay geri alım programı (spec 17c5cd50ff86) | KAP olay testi: 159 olay, 20 gün: piyasaya göre %−0,33, t −0,2. |
| 2026-12-23 | OLAY-KAP-v1: Pay geri alım işlemi (spec 17c5cd50ff86) | KAP olay testi: 1.082 olay, 20 gün: piyasaya göre %+0,02, t 0,04 — fark yok. |
| 2026-12-23 | OLAY-KAP-v1: Kâr payı dağıtımı (spec 17c5cd50ff86) | KAP olay testi: 2.347 olay, 10 gün: piyasaya göre %−0,68, t −2,7. |
| 2026-12-25 | KESİŞME-BIST-v1: turuncu/yeşil etiket (TL mum boyu, linreg 300), 1s-2s-4s-günlük-haftalık (spec 59f9d470a807) | 623 hisse, 5 dilim × 4 giriş: hiçbiri kapıyı geçmedi (en iyi 4s turuncu t 2,0, aile p 0,22). Günlükte benzer hisseden kötü (t −2,2). 4s + düşük ciro umut verici ama 43 işlem, yetersiz. |
| 2026-12-25 | KESİŞME-BIST-v2: aynı etiket, mum boyu yüzdeyle (spec 1478ffd393f1) | 623 hisse: hiçbir dilim kapıyı geçmedi; en iyi 4s turuncu 71 işlem, t 1,0, aile p 0,63. Etiket v1'den de seyrek. |

## Çalışan / izlenen

| Sistem | Durum |
|---|---|
| İstatistik Lab sıralaması (`bist_lab.py`) | 🧪 Sıralama gücü kanıtlı (IC t≈4,9), portföy testi geçmedi → günlük raporda izleme listesi. |
| BIST-TREND ileri test (`bist_ileri.py`) | 🧭 23.12.2026'da ön-kayıtla başladı; karar 30.06.2027. |
| Balina motoru | 🧪 Walk-forward t≈2,2 (sınırda); canlı karne birikiyor. |
| Mini-Aladdin | ℹ️ Risk ölçüm aracı (kazanç sistemi değil). |
