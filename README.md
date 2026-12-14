# bist-yatirim

Otomatik e-posta ile gelen iki BIST raporu. Raporlar GitHub Issue olarak açılır ve depo sahibine atanır; GitHub e-postayı buradan gönderir.

| Rapor | Ne zaman | Dosya |
|---|---|---|
| **Haftalık yatırım raporu** | Pazartesi 07:07 (yedek: 07:37, 08:19) | `haftalik_rapor.py` · `.github/workflows/haftalik-rapor.yml` |
| **Sabah alım listesi** | Hafta içi her gün 07:17 (yedek: 07:43, 08:13, 08:41) | `bist_alim.py` · `.github/workflows/sabah-alim.yml` |

Aynı gün veya hafta için rapor zaten açıldıysa yedek tetiklemeler hiçbir şey yapmadan biter.

## Haftalık yatırım raporu
- **Özet:** XU100'ün haftalık, aylık ve 12 aylık getirisi, portföy değeri.
- **Portföy takibi:** `data/yatirim_plani.json` dosyasındaki işlemlerden toplam yatırılan, güncel değer ve kâr/zarar. Aynı tutarlar aynı günlerde XU100'e yatırılsaydı ne olacağı da yanında gösterilir.
- **Bu ayın katkısı:** Aylık katkı (50.000 TL), senin hedef ağırlıklarına göre bölünür; hedefin altında kalan kaleme daha fazla gider.
- **BIST hisse senedi/endeks fonları:** TEFAS verisiyle tarafsız karşılaştırma: 1/3/6/12 aylık getiri, oynaklık, son 12 ayın en büyük düşüşü.
- **Kapsam dışı:** Para piyasası fonu, mevduat, yabancı hisse fonları, serbest ve değişken fonlar.

## Sabah alım listesi
- **Setup'lar:** Likidite süpürme + geri alım, BOS → Fibonacci OTE + dolmamış FVG geri çekilmesi, BANKER.
- **Seviyeler:** Yapısal stop, likidite tepesi ve Fibonacci 1,272 hedefleri.
- **Olasılıklar:** GARCH(1,1)-t + Monte Carlo ile "hedef stoptan önce gelir mi" olasılığı ve beklenen R.
- **Doğrulama (11.12.2026, 604 hisse, 5 yıl, 300 permütasyon):** Hiçbir setup'ın giriş günü, aynı stop/hedef geometrisiyle rastgele bir günde girmekten anlamlı olarak iyi değil. Monte Carlo olasılıkları ise kalibre çıktı. Liste bu yüzden **izleme / paper-trade** amaçlıdır.
- **Yeniden sınamak için:** Actions → BIST sabah alım listesi → Run workflow → `mod = dogrulama`.

## Plan dosyası
```json
{
  "aylik_katki": 50000,
  "hedef": {"FON:AKU": 0.6, "HISSE:THYAO": 0.4},
  "islemler": [
    {"tarih": "2026-12-15", "kalem": "FON:AKU", "adet": 1000, "fiyat": 12.34}
  ]
}
```
Fon ve hisse seçimi yatırımcıya aittir. Bu araçlar bilgi verir, yatırım tavsiyesi vermez.

## Veri
- **Fonlar:** TEFAS JSON API (`/api/funds/...`)
- **Hisseler:** tvDatafeed (`skumova/tvdatafeed` fork'u), `exchange="BIST"`
- **Hisse evreni:** TradingView tarayıcısı

## Yerel test
```bash
pip install -r requirements.txt
python bist_alim.py --selftest
```
