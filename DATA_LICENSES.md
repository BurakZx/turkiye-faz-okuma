# Veri lisansları ve kaynaklar / Data licences and sources

Bu depo **dalga formu, olay kataloğu veya faz okuma listesi içermez.** Kaynakların yeniden dağıtım koşulları kontrol tarihinde (2026-12-21) açıkça doğrulanamadığı için bu dosyalar paylaşılmadı. Yalnızca birleştirilmiş sonuç tabloları (F1, güven aralıkları, sayımlar) paylaşıldı.

| Kaynak | Kullanım | Koşul (kontrol edilen) | Karar |
|---|---|---|---|
| ISC Bulletin, DOI 10.31905/D808B830 | faz okumaları (referans) | ISC "Citing" sayfası: bültenden alınan veri her zaman atıf almalıdır (akademik/ticari). Bir lisans metni (ör. CC BY) o sayfada ve arama sayfasında bulunamadı; ayrıntı ISC Data Management Policy'dedir (https://www.isc.ac.uk/include/ISC-DMP_approved-by-GC2023.pdf), okunamadı. Atıf: International Seismological Centre, On-line Bulletin, https://doi.org/10.31905/D808B830 | okuma listeleri paylaşılmadı |
| KOERI FDSN, ağ KO, DOI 10.7914/SN/KO | dalga formları | FDSN ağ sayfasında lisans veya yeniden dağıtım koşulu belirtilmemiş; yalnızca DOI var. Atıf: Kandilli Observatory and Earthquake Research Institute (1971), KOERI, FDSN, https://doi.org/10.7914/SN/KO | dalga formları paylaşılmadı |
| USGS ComCat (olay listesi) | olay seçimi | USGS verisi genel olarak kamu malıdır ve kaynak gösterilmelidir; bu depoda kontrol edilmedi ve olay listeleri yine de paylaşılmadı (ISC okumalarıyla birleşik) | paylaşılmadı |
| SeisBench önceden eğitilmiş ağırlıklar (PhaseNet, EQTransformer) | karşılaştırma | SeisBench kendi koşullarıyla indirir; depoya konmadı | paylaşılmadı |

## Veriyi yeniden indirme

```bash
python src/veri_olcekle.py --max-olay 150        # ana küme (USGS olay listesi + ISC bülteni + KOERI FDSN); tekrar çalıştırarak sürdür
python src/veri_olcekle_ek.py --etiket y2010 ... # ek kümeler (bkz. README)
python src/kapsam_ve_bolme.py                    # kapsam ve olay bazlı zaman sıralı bölme
```

Veri, `veri/` altına yazılır (git dışı). İndirmeden önce ilgili sağlayıcının güncel kullanım koşullarını okuyun.

Not: Bu dosyada yer alan koşul özetleri hukuki görüş değildir.
