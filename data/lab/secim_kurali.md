# BIST varyant denemesi — SEÇİM KURALI (kilitli)

Onay: 30.12.2026, Sertan. Kural ara sonuçlara bakılmadan yazıldı ve **24.02.2027'ye kadar değiştirilmez**.
Sayısal değerler `data/lab/secim_kurali.json` dosyasında, uygulama `varyant.py` → `secim()` içinde.

Kapsam: yalnız 29.12.2026 – 26.01.2027 arasında kaydedilen listeler. Ölçüm `varyant.py`'deki gibi
(20 iş günü, önce +%20 hedef / önce −%10 stop, %0,26 maliyet, XU100'e fark).

1. **Ölçü:** XU100'e fark (maliyet düşülmüş). Önce her günün listesinin ortalaması alınır, sonra bu
   günlerin ortalaması. Böylece aynı hisse birçok günde çıktığında sonucu tek başına çekemez.
2. **Asgari örnek:** En az 15 günlük liste, 60 ölçülmüş işlem ve 15 farklı hisse. Kırılım varyantında
   yalnız tetiklenen işlemler sayılır.
3. **Geçme şartları:** Ortalama fark sıfırın üstünde; günlerin en az %55'inde liste XU100'ü geçmiş;
   en çok katkı yapan 3 hisse çıkarılınca da fark sıfırın üstünde.
4. **Kazanan:** Şartları geçenler arasında ortalama farkı en yüksek olan.
5. **Beraberlik:** İlk iki arasındaki fark 1 puandan azsa stop oranı düşük olan kazanır. Stop oranları da
   5 puan içindeyse daha basit olan seçilir: ana liste (büyüklük-nötr), ham, potansiyel-hemen,
   potansiyel-kırılım, gölge modeller.
6. **Hiçbiri geçemezse:** Ana liste olduğu gibi devam eder, "kanıtlanmadı" notuyla. Yeni deneme kararı Sertan'ın.
7. **Gölge model:** Sürekli öğrenmeye geçmek için gölge modelin kendi sabit karşılığını (çekirdek gölge →
   ana liste, potansiyel gölge → potansiyel-hemen) bu kurala göre geçmesi gerekir.
8. **Kilit:** 24.02.2027'ye kadar kural, ölçüm ve varyant listesi değişmez. Bir hata çıkarsa düzeltme bütün
   varyantlara aynı anda uygulanır ve kayda geçer.

Karar günü (24.02.2027 ve sonrası) akşam raporu kuralı otomatik uygular, sonucu maile ve
`data/lab/secim_sonucu.md` / `.json` dosyalarına yazar. Kazananı ana liste yapmak Sertan'ın onayıyla olur.
