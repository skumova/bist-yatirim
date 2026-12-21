# bist-yatirim

Tek bir otomatik e-posta: **BIST hisse senedi alım listesi**. Fon, para piyasası ve mevduat yok.
Rapor GitHub Issue olarak açılır ve depo sahibine atanır; GitHub e-postayı buradan gönderir.

| Ne | Ne zaman |
|---|---|
| Hisse alım listesi | Her iş günü seans kapanışından sonra: 18:37 (yedekler: 20:13, 22:07, 00:41, 03:23, 05:47) |
| + Haftalık portföy bölümü | Cuma kapanışı raporunun sonunda |

GitHub'ın zamanlayıcısı saatlerce gecikebildiği için tarama kapanıştan hemen sonra başlar ve gece boyunca yedek denemeler yapılır. Böylece mail ertesi sabah seans açılmadan önce gelir. Aynı kapanış için rapor zaten açıldıysa yedek tetiklemeler hiçbir şey yapmadan biter.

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

## 🐋 Balina motoru (`balina_motoru.py`, `.github/workflows/balina.yml`)
Büyük paranın (yabancı / BlackRock) izini sürer ve kendini sınayarak geliştirir.

| Ne | Ne zaman | Mail |
|---|---|---|
| Günlük veri + rejim + birikim skoru | Hafta içi 18:47 | Yalnız **rejim değişirse** |
| Haftalık rapor + karne + öğrenme | Cumartesi 10:17 | Her hafta |
| Ağırlık önerisi | Öğrenme kanıt eşiğini geçerse | Pull Request (onayın gerekir) |

- **Rejim (-4..+4):** XU100'ün dolar bazlı trendi · gelişen piyasalara (EEM) göre göreli güç · BlackRock TUR ETF'inde para akışı · USDTRY kur stresi → RİSK-ON / NÖTR / RİSK-OFF.
- **Birikim skoru (0-100):** CMF, OBV eğimi, sessiz birikim (OBV ↑ fiyat yatay), balina günleri (yüksek hacimli güçlü kapanış), dağıtım günleri (ceza), 60g göreli güç, MA50. Liste: skor ≥ 60, en fazla 15 hisse, 2·ATR stop.
- **BlackRock sepeti:** iShares MSCI Turkey (TUR) sepeti ve pay sayısı her gün `data/balina/` altına kaydedilir → ağırlık değişimleri ve ETF'e giren/çıkan dolar.
- **Kendini geliştirme:** Her günün listesi `tahminler.csv`'ye yazılır, 20 işlem günü sonra XU100'e karşı karne çıkar. Haftalık öğrenmede bileşenlerin bilgi katsayıları (IC) point-in-time likiditeyle, örtüşmesiz dönemlerde ölçülür. Yeni ağırlıklar walk-forward sınanır, yani her dönem yalnızca kendinden önceki veriden öğrenir. Eşleştirilmiş t ≥ 1,5 ve en az 24 dönem şartı sağlanırsa PR açılır. **Canlı ağırlıklar (`data/balina/agirliklar.json`) yalnızca PR'ı birleştirince değişir.**
- **Elle çalıştırma:** Actions → Balina motoru → Run workflow → `gunluk` / `haftalik` / `selftest`.
- PR'ın otomatik açılabilmesi için: Settings → Actions → General → "Allow GitHub Actions to create and approve pull requests". Bu kapalıysa öneri Issue olarak gelir.

## 🧭 Mini-Aladdin (`mini_aladdin.py`, `.github/workflows/mini-aladdin.yml`)
BlackRock'ın izini sürer, onun gibi düşünür, portföyünün riskini ölçer.

1. **BlackRock'ın izi:** TUR ETF sepeti ve para akışı, Türkiye'ye EEM'e göre ilgi, MSCI gözden geçirme takvimi (pasif fon alım/satım günleri).
2. **Onun gibi düşün:** Rejim → faktörler (değer, kalite, momentum, düşük oynaklık, kurumsal büyüklük) → rejime göre faktör ağırlığı → risk bütçeli **model portföy** (12 hisse, hisse ≤ %15, sektör ≤ %35, ağırlık ∝ 1/oynaklık, ≥ 100M TL hacim).
3. **Risk röntgeni:** Risk katkısı (ağırlık ≠ risk), 1 aylık %95 VaR/CVaR, beta, etkin bahis sayısı, korelasyon çiftleri, likidite (kaç günde çıkılır), en kötü düşüş.
4. **Kriz provası:** BIST −%17 / −%25, USDTRY +%15, petrol +%30, XBANK −%25 ve geçmişin en kötü 20 günü portföye uygulanır.
5. **Ekstra:** Aylık katkının rejime göre dağıtımı (RİSK-ON %100, NÖTR %75, RİSK-OFF %40 piyasaya), uyarılar, model portföy karnesi, faktör kanıtı (walk-forward IC).

| Ne | Ne zaman | Mail |
|---|---|---|
| Günlük güncelleme → `data/aladdin/panel.json` (canlı panel) | Hafta içi 19:07 | Portföyünde 🔴 uyarı varsa |
| Haftalık rapor | Pazar 20:17 | Her hafta |

Portföy: `data/yatirim_plani.json` → `islemler` (`{"tarih","hisse","adet","fiyat"}`; satış için `"tip": "satis"`). Boşsa model portföy analiz edilir.
