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

## Çalışan / izlenen

| Sistem | Durum |
|---|---|
| İstatistik Lab sıralaması (`bist_lab.py`) | 🧪 Sıralama gücü kanıtlı (IC t≈4,9), portföy testi geçmedi → günlük raporda izleme listesi. |
| BIST-TREND ileri test (`bist_ileri.py`) | 🧭 23.12.2026'da ön-kayıtla başladı; karar 30.06.2027. |
| Balina motoru | 🧪 Walk-forward t≈2,2 (sınırda); canlı karne birikiyor. |
| Mini-Aladdin | ℹ️ Risk ölçüm aracı (kazanç sistemi değil). |
