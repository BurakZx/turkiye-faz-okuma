"""Round 3: one table with EVERY idea tried (also the failures) and its validation result. Output sonuclar/tur3/fikirler.csv.
S/P F1 on the validation halves V1 and V2 (thresholds chosen on V1); 3-seed groups are averaged over seeds."""
import csv
from pathlib import Path
import pandas as pd
SON = Path(__file__).resolve().parents[1] / "sonuclar"
v = pd.read_csv(SON / "tur3" / "dogrulama_ozet.csv")
def f(adlar, yar, faz):
    x = v[(v.aday.isin(adlar)) & (v.yarim == yar) & (v.faz == faz)].F1
    return round(float(x.mean()), 3) if len(x) else ""
def satir(no, grup, varyant, adlar, hukum):
    return {"no": no, "grup": grup, "varyant": varyant, "S_V1": f(adlar, "V1", "S"), "S_V2": f(adlar, "V2", "S"),
            "P_V1": f(adlar, "V1", "P"), "P_V2": f(adlar, "V2", "P"), "hukum": hukum}
D = ["T3:t3_damit_a0:crnn", "T3:t3_damit_a0_s1:crnn", "T3:t3_damit_a0_s2:crnn"]
R = [
 satir(1, "Temel", "Hazır PhaseNet-stead", ["PN-stead"], "karşılaştırma"),
 satir(2, "Temel", "S ağırlıklı CRNN (ikinci tur, 3 tohum ort.)", ["S3-s42", "S3-s1", "S3-s2"], "karşılaştırma"),
 satir(3, "Temel", "Topluluk-B (ikinci tur)", ["S3x3+FT3+PN-stead"], "ikinci tur adayı"),
 satir(4, "Yöntem 1 damıtma", "alfa 0,5 (etiket + öğretmen), %30 rastgele pencere", ["T3:t3_damit:crnn"], "kötü; bırakıldı"),
 satir(5, "Yöntem 1 damıtma", "alfa 0 (yalnızca öğretmen), %50 rastgele pencere, 3 tohum ort.", D, "ADAY: CRNN-D"),
 satir(6, "Yöntem 1 damıtma", "alfa 0, %80 rastgele pencere (1 tohum)", ["T3:t3_damit_a0_r8:crnn"], "fark yok; bırakıldı"),
 satir(7, "Yöntem 1 damıtma", "alfa 0,2 (1 tohum)", ["T3:t3_damit_a2:crnn"], "fark yok; bırakıldı"),
 satir(8, "Yöntem 1 damıtma", "öğretmen: PN-instance eklenmiş topluluk, 3 tohum ort.", ["E5-s42", "E5-s1", "E5-s2"], "CRNN-D'den ayırt edilemez; bırakıldı"),
 satir(9, "Yöntem 2 kendi kendine eğitim", "damıtma ile birlikte (öğretmen olasılıkları = yumuşak sahte etiket)", D, "damıtma satırı 5 ile aynı"),
 {"no": 10, "grup": "Yöntem 3 öz denetimli ön eğitim", "varyant": "denenmedi", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "denenmedi: süre ve beklenen getiri düşük"},
 satir(11, "Yöntem 4 / veri (c) küresel ön eğitim", "STEAD parçası (20.000 iz, Türkiye kutusu dışı) ön eğitim + Türkiye ince ayarı (1 tohum)", ["T3:t3_stead_ft:crnn"], "S'de kötü; bırakıldı"),
 satir(12, "Yöntem 5 fizik farkındalıklı kod çözme", "PhaseNet-stead + 'S, P'den sonra gelmeli' kod çözme", ["PN-stead__kod0.3_0.3"], "etkisiz (±0,005); bırakıldı"),
 satir(13, "Yöntem 5 fizik farkındalıklı kod çözme", "Topluluk-B + aynı kod çözme", ["S3x3+FT3+PN-stead__kod0.3_0.3"], "etkisiz; bırakıldı"),
 {"no": 14, "grup": "Yöntem 5 fizik farkındalıklı kod çözme", "varyant": "komşu istasyon uyumu", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "denenmedi"},
 satir(15, "Yöntem 6 model birleşimi", "Topluluk-B + PhaseNet-instance (Topluluk-E)", ["S3x3+FT3+PN-stead+PN-instance"], "ADAY: Topluluk-E (en iyi doğrulama)"),
 satir(16, "Yöntem 6 model birleşimi", "Topluluk-B + EQT-stead", ["S3x3+FT3+PN-stead+EQT-stead"], "Topluluk-E'den iyi değil"),
 satir(17, "Yöntem 6 model birleşimi", "Damıtılmış 3 CRNN + Topluluk-E bileşenleri", ["D3+S3x3+FT3+PN-stead+PN-instance"], "Topluluk-E'den iyi değil"),
 satir(18, "Yöntem 7 test zamanı artırma", "PhaseNet-stead + zaman kaydırma ortalaması", ["TTA:PN-stead"], "kötü (zamanlama bulanıyor); bırakıldı"),
 satir(19, "Yöntem 7 test zamanı artırma", "Topluluk-B + zaman kaydırma ortalaması", ["TTA:S3x3+FT3+PN-stead"], "kötü; bırakıldı"),
 {"no": 20, "grup": "Yöntem 8 girdi fikirleri", "varyant": "polarizasyon, spektrogram kanalı", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "denenmedi"},
 {"no": 21, "grup": "Veri (a)", "varyant": "ISC M 3,0-3,49: ilk 36 olaydan 2'sinde KOERI dalga formu", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "uygulanamaz; indirme durduruldu"},
 {"no": 22, "grup": "Veri (a)", "varyant": "ISC M 4,0-4,49, 2010-2019: 473 olay, 38'i kullanılabilir", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "çok az; vazgeçildi"},
 {"no": 23, "grup": "Veri (b)", "varyant": "başka FDSN merkezleri (HL, GE, HT, TU)", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "ikinci turdan önce denendi; katkı yok"},
 {"no": 24, "grup": "Veri (d)", "varyant": "etiketsiz kayıtlar", "S_V1": "", "S_V2": "", "P_V1": "", "P_V2": "", "hukum": "yalnızca damıtmada rastgele pencereler olarak"},
]
pd.DataFrame(R).to_csv(SON / "tur3" / "fikirler.csv", index=False)
print(pd.DataFrame(R)[["no", "varyant", "S_V1", "S_V2", "P_V1", "P_V2"]].to_string(index=False))
