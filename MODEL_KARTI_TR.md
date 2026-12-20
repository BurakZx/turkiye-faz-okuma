# Model kartı (yerel taslak, 19 Aralık 2026)

Bu belge yalnızca yerel bir taslaktır; hiçbir yerde yayımlanmamıştır. "Bulgular" bölümündeki sayılar tasarım sırasında doğrulama ve eski test kümeleriyle elde edilmiştir; "Nihai değerlendirme" bölümü ise dondurulmuş modellerin 2026 yılı olaylarındaki tek seferlik sonucudur ve esas sonuç odur.

## Modeller
- **CRNN**: Çok ölçekli evrişim, üç kodlayıcı bloğu, iki katmanlı çift yönlü GRU ve atlama bağlantılı üç çözücü bloğundan oluşur. Girdi 30 saniyelik, 100 Hz, üç bileşenli pencere; çıktı [gürültü, P, S] olasılık serisidir. Sıfırdan eğitilmiştir (357.571 parametre). Kayıp: faz çevresinde ağırlıklandırılmış BCE ve yerel pencereli yumuşak-argmax zaman terimi.
- **PhaseNet-STEAD (ince ayarlı)**: SeisBench PhaseNet modeli STEAD ağırlıklarından başlayarak aynı veriyle ince ayar yapılmıştır. CRNN için adil karşılaştırma tabanıdır.
- Karşılaştırma için eğitilmeden kullanılan modeller: PhaseNet ve EQTransformer (SeisBench `original`, `stead`, `instance` ağırlıkları).

## Veri
- Olaylar: USGS kataloğu, Türkiye çevresi (enlem 35,5-42,5; boylam 25,5-45,0). Ana küme 2020-2025, M 4,5 ve üzeri, 541 olay.
- Referans okumalar: ISC bülteni; ISK (Kandilli) ya da AFAD ajansının bildirdiği P ve S okumaları. Ana kümede 19.891 okuma (12.240 P, 7.651 S).
- Dalga formu: yalnızca KOERI FDSN servisi. Okumaların yaklaşık %21'inin dalga formu vardır; AFAD kaynaklı okumaların büyük bölümü için dalga formu erişilemediğinden bu bir sınırlılıktır (AFAD'ın kendi dalga formu portalına erişim sağlanamamıştır).
- Ek KOERI kümeleri (ayrı klasörlerde, kaynak sütunuyla): 2010-2019 M 4,5 ve üzeri (334 olay), 2020-2025 M 4,0-4,5 (1.262 olay). 2000-2009 kümesi kullanılamaz bulundu (23 S okuması). AFAD TU ağı (11 istasyon) ve Yunanistan/GEOFON istasyonları ayrıca denendi.
- Bölme olay bazında ve zamana göre yapılmıştır (eğitim, doğrulama, test); ek kümelerde bölme olay kimliğinin özetinden, indirmeden önce belirlenmiştir. 2026 yılı olayları (M 4,0 ve üzeri, 82 olay) hiçbir seçimde kullanılmamış nihai test kümesidir.

## Değerlendirme yöntemi
- Eşleştirme: aynı istasyon ve fazda model okuması ile referans okuma arasındaki fark P için 0,5 s, S için 1,0 s içindeyse doğru kabul edilir. Kesinlik, duyarlılık, F1 ve ortalama mutlak hata hesaplanır. Yanlış pozitifler yalnızca o faz için referansı olan istasyonlarda sayılır; bu, kesinliği olduğundan yüksek gösterir.
- Faz başına olasılık eşikleri yalnızca doğrulama kümesinde seçilir. Güven aralıkları test olayları üzerinde önyükleme (bootstrap, 1000 tekrar) ile hesaplanır.

## Bulgular (özet)
- Eğitimsiz modeller ile ince ayarlı PhaseNet ve CRNN, eşik doğrulama kümesinde seçildiğinde test kümesinde birbirine yakındır: P için F1 yaklaşık 0,70-0,75, S için yaklaşık 0,66-0,76. CRNN ile ince ayarlı PhaseNet arasındaki fark istatistiksel olarak desteklenmemiştir (P için -0,002 [-0,021; +0,026], S için -0,035 [-0,088; +0,018]).
- Bu nedenle "CRNN F1 değerini artırır" varsayımı (H3) desteklenmemiştir. Veriyle desteklenen ifade: CRNN, çok daha az eğitim verisiyle önceden eğitilmiş ve ince ayarlı modellerle P fazında rekabet edebilir düzeydedir. (Gürültüde yanlış okuma konusunda daha önce yazılan "daha sakin" ifadesi nihai modeller için doğrulanmamıştır; aşağıya bakınız.)
- S fazındaki ortalama sapma küçüktür (yaklaşık +0,05 s) ancak olaydan olaya değişir (-0,62 ile +0,22 s arası); bu, modelden çok referans okuma geleneğiyle ilgili olabilir.
- Referans okumaların yaklaşık %90'ında zaman noktasında net bir varış görülür (STA/LTA denetimi); bu denetimden geçenlerde tüm modellerin F1 değeri yaklaşık 0,04 artar, sıralama değişmez.
- Gürültü kayıtlarında yanlış okuma (tasarım sırasındaki ara sürümler: CRNN-v3, PhaseNet-w5; 249 kayıt): CRNN-v3 saatte 0,7 P / 3,2 S, PhaseNet-w5 1,9 / 4,2; eğitimsiz modeller P için 2,6-5,9, S için 3,6-11,5. **Bu ara sürüm sayıları nihai modeller için geçerli değildir;** nihai modellerin sonucu aşağıdaki "Gürültüde yanlış okuma (nihai modeller)" bölümündedir.
- Olasılıklar iyi kalibre değildir. Ara sürümlerde (CRNN-v3, PhaseNet-w5) ECE 0,18-0,53. **Nihai modellerde (yalnızca doğrulama verisi, 3 tohum, en küçük-en büyük; 2026 testi kullanılmadı; `sonuclar/kalibrasyon_final.csv`):** CRNN için ECE P 0,10-0,12, S 0,21-0,30; ince ayarlı PhaseNet için P 0,29-0,32, S 0,43-0,53; hedef (0,05 ve altı) hiçbirinde sağlanmadı. %90 kesinlik: ince ayarlı PhaseNet hiçbir eşikte, CRNN yalnızca yüksek eşiklerde (P 0,69-0,76, 3 tohumdan 2'sinde; S 0,49-0,56, 3'ünde) ulaştı; bu yalnızca referanslı istasyonlarda ve doğrulamada ölçüldü, test kümesinde sınanmadı. Bu nedenle servis otomatik kabul yapmaz; tüm okumalar analiste gider.

## Nihai değerlendirme (dondurulmuş modeller, 2026 olayları, tek seferlik)
- Eğitim: Ana küme ile 2010-2019 (M 4,5 ve üzeri) ve 2020-2025 (M 4,0-4,5) KOERI kümeleri birlikte kullanılmıştır; kontrol noktası doğrulama F1 değerine göre seçilmiştir. İnce ayarlı PhaseNet ve CRNN için üçer tohum eğitilmiştir. Eşikler yalnızca doğrulama kümelerinde seçilmiş, ardından model ve eşikler dondurulmuştur.
- Test kümesi: 2026 yılına ait, hiçbir seçimde kullanılmamış olaylar (referansı olan 54 olay; 365 P ve 119 S okuması). Değerlendirme yalnızca bir kez yapılmıştır.
- P için F1 (tohum ortalaması, %95 güven aralığı): CRNN 0,779 [0,711; 0,833], ince ayarlı PhaseNet 0,776 [0,697; 0,839]; eğitimsiz modeller 0,699-0,772.
- S için F1: eğitimsiz modeller 0,738-0,777 (en yüksek: EQTransformer-instance 0,777 ve PhaseNet-stead 0,770), ince ayarlı PhaseNet 0,730 [0,643; 0,812], CRNN 0,710 [0,637; 0,780].
- Eşli farklar: CRNN ile ince ayarlı PhaseNet arasında P için +0,004 [-0,018; +0,026], S için -0,019 [-0,066; +0,034]; yani anlamlı bir fark bulunamadı. CRNN, eğitimsiz PhaseNet-stead (-0,059 [-0,101; -0,012]) ve EQTransformer-instance (-0,067 [-0,127; -0,005]) modellerinden S fazında anlamlı biçimde düşüktür; P fazında anlamlı bir fark bulunamadı. Her iki eğitilmiş model P için EQTransformer-original modelinden anlamlı biçimde iyidir (yaklaşık +0,08).
- Sonuç: H3 (CRNN F1 değerini artırır) desteklenmemiştir. Tohumlar arası değişim (CRNN için P 0,767-0,792, S 0,678-0,730) modeller arası farklar kadar büyüktür.

## Gürültüde yanlış okuma (nihai modeller; `sonuclar/gurultu_yanlis_alarm_final_grup.csv`)
- Yöntem: depremden önceki gürültü kayıtları, her model kendi doğrulama eşikleriyle; nihai modellerde üç tohumun ortalaması. İki küme: 249 kayıt (20,8 saat, önceki protokol) ve 699 kayıt (58,5 saat). Kayıtlar küçük deprem içerebilir; değerler üst sınırdır.
- 249 kayıt, saatte P / S: nihai CRNN 2,0 / 3,3; nihai ince ayarlı PhaseNet 5,6 / 9,0; eğitimsiz modeller P için 2,2-6,0, S için 2,5-9,8.
- 699 kayıt: nihai CRNN 6,2 / 12,6; nihai ince ayarlı PhaseNet 11,6 / 19,9; eğitimsiz modeller P için 8,8-19,2, S için 13,0-32,0.
- Yorum: nihai CRNN eğitimsiz modellerin aralığının alt yarısındadır; nihai ince ayarlı PhaseNet üst uçtadır. "KOERI ile eğitilen modeller gürültüde daha sakindir" ifadesi nihai modeller için **doğrulanmamıştır**. Altı eğitimsiz modelin en az üçünün okuma verdiği 318 kayıt çıkarılarak yapılan duyarlılık analizi eğitimsiz modellerin lehine yanlıdır; adil karşılaştırma sayılmaz. Betimleyici karşılaştırmadır.

## Hata analizi (doğrulama verisi; `sonuclar/hata_analizi_ozet.csv`)
- Duyarlılık uzaklıkla düşer: S için 0-50 km'de CRNN 0,90, ince ayarlı PhaseNet 0,93; 150 km üzerinde 0,51 ve 0,56. SNR < 2 sınıfında P için CRNN 0,39, S için 0,16; SNR > 8 sınıfında P 0,78, S 0,97. Büyüklüğün etkisi küçüktür. 2026 test kümesi bu analiz için kullanılmamıştır.

## İkinci tur (20 Aralık 2026; birinci turdan ayrı)
- Amaç: S fazındaki açığı kapatmak. 2026 test kümesi tükenmiş sayıldı; tüm seçimler doğrulama verisinde (iki yarıya bölünerek), sonuç hiç kullanılmamış yeni bir kümede (t35: ISC, Türkiye, M 3,5-3,99, 2010-2026; 230 deprem, 1.537 P ve 530 S okuması) tek seferde alındı. Plan: `IKINCI_TUR_PLANI.md`.
- Denenenler: S ağırlıklı kayıp (S ağırlığı 1,5 -> 3), ince ayar varyantları, veri artırma, topluluklar. CRNN-S3 = S ağırlığı 3 ile eğitilmiş CRNN (3 tohum). **Topluluk-B** = üç CRNN-S3 + üç ince ayarlı PhaseNet + hazır PhaseNet-stead (olasılık ortalaması); **Topluluk-C** = üç CRNN-S3 + üç ilk tur CRNN + hazır PhaseNet-stead. Topluluklar "CRNN" değildir; içlerinde hazır model vardır.
- Yeni test, F1 [%95 GA]: CRNN-S3 P 0,791, S 0,723 [0,686; 0,758]; Topluluk-B P 0,797, S 0,774 [0,736; 0,812]; PhaseNet-stead P 0,765, S 0,769; EQTransformer-instance P 0,800, S 0,764; ilk tur CRNN P 0,790, S 0,680.
- Eşli farklar (S, birincil): Topluluk-B - PhaseNet-stead 0,005 [-0,011; 0,020], - EQTransformer-instance 0,010 [-0,018; 0,038]: anlamlı bir fark bulunamadı. CRNN-S3 - ilk tur CRNN 0,042 [0,024; 0,059] (anlamlı iyileşme), ama CRNN-S3 - PhaseNet-stead -0,047 [-0,074; -0,022] (anlamlı kayıp).
- Yeni testte ilk tur CRNN, S'de ince ayarlı PhaseNet'in anlamlı biçimde gerisinde: -0,065 [-0,093; -0,038] (PhaseNet-stead'e göre -0,089 [-0,117; -0,061], EQTransformer-instance'a göre -0,084 [-0,114; -0,054]); P'de ince ayarlıdan anlamlı bir fark bulunamadı (0,011 [-0,002; 0,024]). Bu, H3'ün desteklenmediğini (2026'da 119 S okumasıyla anlamlı fark bulunamamıştı; burada 530) daha güçlü kanıtlar; uyarı: daha küçük depremler.
- S ağırlıklı CRNN ilk tur CRNN'den anlamlı iyi (0,042 [0,024; 0,059]); ince ayarlı PhaseNet'e göre -0,023 [-0,045; -0,000] (sınırda gerisinde). CRNN S'de iyileşti ama en iyi hazır modelleri geçemedi.
- Topluluk-B (bir topluluk, "CRNN" değil), ince ayarlı PhaseNet'ten P'de (0,017 [0,006; 0,029]) ve S'de (0,029 [0,011; 0,048]) anlamlı iyi; PhaseNet-stead ve EQTransformer-instance'a göre S'de, EQTransformer-instance'a göre P'de anlamlı bir fark bulunamadı; PhaseNet-stead'e göre P'de anlamlı yüksek (0,031 [0,017; 0,044]).

## Kullanım amacı ve sınırlılıklar
- Amaç: Türkiye bölgesel sismik kayıtlarında (3 bileşen, 100 Hz, yerel ve bölgesel uzaklık) analistin kararını destekleyen önerilerdir. Erken uyarı, akış verisi ya da incelemesiz katalog yayını için uygun değildir.
- Sınırlılıklar: Referanslar bülten okumalarıdır ve elle doğrulanmamıştır; yalnızca KOERI dalga formları kullanılmıştır; S okumalarının sayısı sınırlıdır ve güven aralıkları geniştir; AFAD dalga formlarına erişilemediğinden AFAD istasyonları büyük ölçüde dışarıda kalmıştır.
- Yeniden üretme: `YENIDEN_URETME.md` dosyasına bakınız.
