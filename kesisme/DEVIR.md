# BIST KESİŞME TARAMASI — devir notu (25.12.2026)

> **KAPANDI (25.12.2026, Sertan):** KESİŞME BIST'te alım sinyali olarak kullanılmayacak, tarama kurulmadı. 966 turuncu bulundu, 832'si test edildi. Yeniden açmak için yeni spec ve Sertan'ın onayı gerekir. Aşağısı arşivdir.

**Amaç (Sertan):** KESİŞME etiketinin BIST'te hangi zaman diliminde ve hangi şartlarda tuttuğunu, nerede yanıldığını bulmak; taramayı yalnız en iyi dilime göre yapıp en uygun hisseyi sade ve anlaşılır vermek. Bu sohbet yalnız BIST içindir; kripto kesişme taraması ayrı sohbette ve skumova/kripto-dalga-lab deposunda sürer, burada değiştirilmez.
**Durum (25.12.2026):** Ölçüldü (spec_kesisme_bist_v1.json, hash 59f9d470a807; 623 hisse, 5 dilim). HİÇBİR dilim kapıyı geçmedi → spec gereği tarama KURULMADI, AL yok. Çalışma `kesisme-bist` dalında.
- Etiket BIST'te çok seyrek: TL fiyat yükseldikçe mumlar büyür, fark sıfırın altına inmez. THYAO, ASELS, GARAN gibi büyüklerde indirilen geçmişte hiç turuncu yok.
- Veri: 1s 2024'ten, 2s 2022'den, 4s 2020'den, günlük ve haftalık çok daha eskiden. Düzeltilmemiş bölünme az (dilim başına 2-14), bu pencereler atılıyor.
- Kripto kuralı (T1 + düşük ciro + yeni mum değil): 4s 43 işlem, net %+3,55, benzer hisse %−0,78, t 1,9 (en iyi 3 işlem hariç %+1,3); 2s 43 işlem, %+4,26 / %+1,52, t 1,6; günlük 79 işlem, benzer hisseden KÖTÜ (t −1,7); 1s fark yok. Örnek 60'ın altında, kanıt değil. 4s'te yılda ~7 sinyal gelir → 30 canlı sinyal ~4 yıl.
- 4s'te şartsız turuncuda doğrulanan etkiler: düşük ciro iyi; büyük mum ve SAR'ın fiyat altında olması kötü.
- Haftalıktaki yüksek ortalama tek hisseden (EMNIS 2020, +%1.203); dikkate alınmaz.
- TradingView eşleştirmesi YAPILDI (Sertan'ın kendi grafiği, günlük, 25.12.2026): GZNMI, BORLS, TEKTU, EUREN, KLRHO, KONTR, SMRVA, YYAPI etiketleri renk, sıra ve (grafikten okunabildiği kadar, ~1 mum) tarih olarak hesapla aynı; THYAO ve ASELS'te görünen dönemde etiket yok. 4 saatlik doğrulanamadı: hesap Basic plan, gün içi kapalı.
- Kodlar: kesisme/veri.py (indir + say), arastir.py (test), durum.py (güncel etiketler); tetik/kesisme.txt ilk satırına betik adı yazılınca .github/workflows/kesisme.yml koşar. Sonuçlar data/kesisme/.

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

## v2: yüzdeli mum boyu (25.12.2026, spec 1478ffd393f1)
Hiçbir dilim geçmedi (t eşiği 2,7). Etiket artmadı, azaldı: 4s 175 yerine 71, günlük 25, haftalık 0. 4s + düşük ciro 24 işlem, net %+1,87, benzer hisse %−0,80, t 0,9. Kod: kesisme/arastir2.py.

## Sıradaki
Yok, konu kapandı.

## Kurallar
Sertan'la sade Türkçe, kısa rapor; elenenler raporda görünmez. ELENENLER.md / elenenler.json'a bak, elenen tekrar denenmez. Sonucu gördükten sonra kural değiştirilmez; yeni fikir = yeni spec + onay. Canlı sınavı geçmeden "al" denmez, işlem emri verilmez. Mevcut BIST işleri (lab, bist_ileri, balina, sabah-alim) değiştirilmez.
