# BIST KESİŞME TARAMASI — devir notu (25.12.2026)
**Amaç (Sertan):** KESİŞME etiketinin BIST'te hangi zaman diliminde ve hangi şartlarda tuttuğunu, nerede yanıldığını bulmak; taramayı yalnız en iyi dilime göre yapıp en uygun hisseyi sade ve anlaşılır vermek. Bu sohbet yalnız BIST içindir; kripto kesişme taraması ayrı sohbette ve skumova/kripto-dalga-lab deposunda sürer, burada değiştirilmez.
**Durum:** BIST'te HENÜZ HİÇBİR ŞEY ÖLÇÜLMEDİ. Kriptodaki sonuç (12 saat + düşük hacim) BIST için geçerli sayılmaz.

## Kesinleşen formüller (TradingView değerleriyle birebir)
- Mavi = linreg(high,300,0), kırmızı = linreg(low,300,0). 🟠 turuncu: mavi kırmızıyı yukarı keser; 🟢 yeşil: aşağı keser. Yani fark = linreg(high−low,300): yön değil, mum boyu. Açık kod: tr.tradingview.com/chart/BTCUSDT/1kI49IEe/
- Turuncu iki sebeple gelir: yeni büyük mum ya da 300 mum önceki büyük mumun hesaptan çıkması (eski_pump).
- TSI (alt gösterge): çift EMA(9,3) momentum oranı + linreg 10. SAR'lar: 0,02/0,02/0,2 ve 0,03/0,03/0,2.
- Göstergenin çizilmeye başladığı ilk ~10 mumdaki etiket sayılmaz.

## Hazır kod: kesisme/kripto_ornek/ (kopya, referans)
ogren.py: formül, işlem kuralı, 37 şart, haftalık kümelenmiş t, yürüyen sınav · harita.py: çok dilimli araştırma, giriş türleri, şart etkisi · tara.py: sade rapor + canlı defter. Binance'e özgü olan yalnız veri çekme, coin listesi ve mum toplama kısmıdır.

## Kriptoda öğrenilenler (BIST'te sınanacak hipotez, kabul değil)
- Kısa dilimler (1-4 saat) kazandırmadı. En iyisi: orta-uzun dilim + düşük hacim + turuncudan sonra SMA20 üstünde ilk kapanış.
- Bozan: turuncunun yeni bir büyük mumla gelmesi; art arda üç yükselen mumdan sonra gelmesi.
- Ayırmayanlar: SAR yönü, yeşil evre süresi, "silkeleme" girişi. İyi görünen örneklerin çoğu piyasanın topluca yükseldiği dönemdendi → karşılaştırma şart.

## BIST'e özgü noktalar
- Veri: tvDatafeed (skumova/tvdatafeed fork'u), exchange="BIST"; evren bist_veri.py (TradingView tarayıcısı). yfinance yok, pandas-ta yok, veri sıralı çekilir. Çalışma alanından TradingView'a erişim olmayabilir → GitHub Actions'ta koş.
- Dilimler: 1s, 2s, 4s, günlük, haftalık. Seans kısa olduğu için 12 saatlik mum yok. ÖNCE her dilimde kaç mum geldiğini ölç: 300 mum gerekir, saatlikte geçmiş kısa kalabilir, haftalıkta 300 hafta (~6 yıl) ister.
- Bölünme/bedelsiz/temettü düzeltmesini kontrol et: düzeltilmemiş bir bölünme sahte dev mum yaratır ve KESİŞME'yi bozar.
- Günlük fiyat limiti: tavan açılışta alım, taban kilitte satış yapılamaz; işlem kuralına ekle. Masrafı BIST'e göre yeniden belirle.
- Hacim eşiği 2M$ değildir; TL ve zamana göre değişen yüzdelik dilim kullan.
- TL enflasyonu her alımı iyi gösterir → aynı an, benzer hacimli hisse ve XU100 ile kıyasla. Borsadan çıkan hisseler evrende yoksa bunu raporda söyle (sonuç iyimser olur).

## Sıradaki
1. Veri keşfi: dilim başına mum sayısı ve düzeltme kontrolü. 2-3 hisse için etiketi Sertan'ın TradingView grafiğiyle eşleştir.
2. Sonucu görmeden spec yaz (kapılar kripto v3 ile aynı mantıkta), bütün hisselerde koş.
3. En iyi dilim + şart → kuralı kilitle, canlı defter başlat, sade tarama raporu.

## Kurallar
Sertan'la sade Türkçe, kısa rapor; elenenler raporda görünmez. ELENENLER.md / elenenler.json'a bak, elenen tekrar denenmez. Sonucu gördükten sonra kural değiştirilmez; yeni fikir = yeni spec + onay. Canlı sınavı geçmeden "al" denmez, işlem emri verilmez. Mevcut BIST işleri (lab, bist_ileri, balina, sabah-alim) değiştirilmez.
