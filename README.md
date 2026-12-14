# bist-yatirim

Tek bir otomatik e-posta: **BIST hisse senedi alım listesi**. Fon, para piyasası ve mevduat yok.
Rapor GitHub Issue olarak açılır ve depo sahibine atanır; GitHub e-postayı buradan gönderir.

| Ne | Ne zaman |
|---|---|
| Sabah hisse alım listesi | Hafta içi her gün 07:17 (yedek: 07:43, 08:13, 08:41) |
| + Haftalık portföy bölümü | Pazartesi mailinin sonunda |

Aynı gün için rapor zaten açıldıysa yedek tetiklemeler hiçbir şey yapmadan biter.

## Alım listesi (`bist_alim.py`)
- **Setup'lar:** Likidite süpürme + geri alım, BOS → Fibonacci OTE + dolmamış FVG geri çekilmesi, BANKER.
- **Her hisse için:** Net ALIŞ ve en fazla alış fiyatı, yapısal STOP, HEDEF 1 (likidite tepesi), HEDEF 2 (Fibonacci 1,272), lot.
- **Olasılıklar:** GARCH(1,1)-t + Monte Carlo (5000 senaryo, 15 gün) ile H1/H2/stop olasılıkları ve beklenen R.
- **Doğrulama (11.12.2026, 604 hisse, 5 yıl, 300 permütasyon):** Hiçbir setup'ın giriş günü, aynı stop/hedef geometrisiyle rastgele bir günde girmekten anlamlı olarak iyi değil. Monte Carlo olasılıkları ise kalibre çıktı. Liste bu yüzden **izleme / paper-trade** amaçlıdır.
- **Yeniden sınamak için:** Actions → BIST sabah alım listesi → Run workflow → `mod = dogrulama`.

## Haftalık bölüm (`haftalik_rapor.py`)
`data/yatirim_plani.json` dosyasından:
- **Takip:** Aldığın hisseler; yatırılan tutar, güncel değer, kâr/zarar, hedef ağırlıktan sapma.
- **Bu ayın katkısı:** 50.000 TL, senin hedef ağırlıklarına göre bölünür; hedefin altında kalan hisseye daha fazla gider. Her hisse için yaklaşık lot da hesaplanır.
- **Kıyas:** Aynı tutarlar aynı günlerde XU100'e girseydi bugün ne olurdu.

```json
{
  "aylik_katki": 50000,
  "hedef": {"THYAO": 0.5, "ASELS": 0.5},
  "islemler": [{"tarih": "2026-12-15", "hisse": "THYAO", "adet": 50, "fiyat": 310.0}]
}
```
Hisse seçimi ve ağırlıklar yatırımcıya aittir. Bu araç bilgi verir, yatırım tavsiyesi vermez.

## Modlar (Actions → Run workflow)
- `tarama`: Mail atar.
- `deneme`: Mail atmaz, haftalık bölüm dahil raporu üretir.
- `dogrulama`: Gerçek veriyle backtest, permütasyon testi ve Monte Carlo kalibrasyonu.

## Veri
- **Fiyatlar:** tvDatafeed (`skumova/tvdatafeed` fork'u), `exchange="BIST"`
- **Hisse evreni:** TradingView tarayıcısı
