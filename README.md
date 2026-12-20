# Türkiye'ye Özgü Sismik Veriler için Otomatik Faz Okuma ve Karar Destek Sistemi

**TR** | [EN](#english)

Türkiye kayıtlarında P ve S dalgalarının varış zamanlarını derin öğrenmeyle okuyan modellerin karşılaştırılması ve okumaların analist tarafından onaylanıp düzeltildiği bir karar destek prototipi (API + SQLite + Streamlit paneli). İstanbul Ticaret Üniversitesi, Bilgisayar Mühendisliği, *Bilişim Tasarım Projesi* (2026-2027).

## Sonuçların dürüst özeti

Özgün model, 357.571 parametreli bir CRNN'dir (`src/crnn_model.py`). Hazır PhaseNet ve EQTransformer ağırlıkları (SeisBench: original, stead, instance) ve ince ayarlı PhaseNet ile karşılaştırıldı. Değerlendirme, her tur için bir kez ve kilit dosyasıyla yapıldı (aşağıya bakın). Tüm sayılar `sonuclar/` altındaki CSV dosyalarındandır.

- **H3 (CRNN, ince ayarlı PhaseNet'ten ve hazır modellerden daha iyidir) desteklenmedi.**
- **CRNN, ince ayarlı PhaseNet'ten daha iyi değildi.** Tur 1 (54 olay): F1 farkı P +0,004 [-0,018; 0,026], S -0,019 [-0,066; 0,034] (`sonuclar/final_2026_farklar.csv`).
- Tur 1'de P F1: CRNN 0,779, ince ayarlı PhaseNet 0,776, eğitimsiz hazır modeller 0,699-0,772. S F1: CRNN 0,710, ince ayarlı PhaseNet 0,730, hazır modeller 0,738-0,777 (`sonuclar/final_2026_f1.csv`). PhaseNet-stead'e göre S farkı -0,059 [-0,101; -0,012].
- **Tur 2** (yeni, dokunulmamış test kümesi): ilk CRNN, S'de PhaseNet-stead'in -0,089 [-0,117; -0,061], EQTransformer-instance'ın -0,084 [-0,114; -0,054] altındaydı. S ağırlıklı CRNN farkı kapattı ama hâlâ PhaseNet-stead'in -0,047 [-0,074; -0,022] altındaydı (`sonuclar/t35_farklar.csv`; çoklu karşılaştırma düzeltmesiz).
- **Tur 3** (yeni test kümesi, 122 olay): S'de damıtılmış CRNN ile en iyi hazır modeller arasında anlamlı fark yoktur (tüm güven aralıkları sıfırı içerir, Holm p >= 0,62). **P'de damıtılmış CRNN, EQTransformer-instance'tan -0,057 [-0,091; -0,024] (Holm p = 0,007) ve EQTransformer-stead'ten -0,057 [-0,093; -0,023] (Holm p = 0,004) anlamlı derecede kötüdür**; PhaseNet-stead ile fark yoktur (+0,001) (`sonuclar/t3_farklar.csv`).
- İlk CRNN'e göre (S +0,098 [0,048; 0,145], Holm p = 0,004) ve ince ayarlı PhaseNet'e göre (S +0,048 [0,015; 0,081], Holm p = 0,020) görülen iyileşmeler **post hoc**'tur: değerlendirmeden sonra görülmüştür ve yeni bir testle doğrulanması gerekir (`sonuclar/tur3/kesif_farklar.csv`).
- Topluluklar (ensemble) **bizim CRNN'imiz değildir**; birkaç modelin birleşimidir ve CRNN başarımı olarak sunulmamalıdır.
- Sınırlılıklar: referans okumalar ISC bülteninden (ISK/AFAD) alındı, bültende elle/otomatik ayrımı yoktur; S referansı P'den azdır; yalnızca KOERI (KO ağı) dalga formları kullanıldı.

## Depo yapısı

```
src/            veri indirme, eğitim (egitim_crnn.py), CRNN (crnn_model.py), değerlendirme ve istatistik betikleri
tests/          pytest testleri
servis/         dikey dilim: api.py (FastAPI + SQLite), panel.py (Streamlit), okuyucu.py
demo_baslat.sh  tek komutla demo (servis + 6 örnek kayıt + panel)
modeller/       dondurulmuş kontrol noktaları (*.pt, PyTorch state_dict, toplam ~170 MB) ve kalibrasyon.json
sonuclar/       özet tablolar (CSV); tur2/ ve tur3/ dondurma ve doğrulama tabloları
sekiller/, diyagramlar/, sekil_betikleri/
veri/           boş (veri git'e eklenmez; bkz. DATA_LICENSES.md ve veri/README.md)
```

`sonuclar/` içinde **olay katalogları ve faz okuma listeleri bulunmaz** (ek_*_katalog/referans, olcek_*, referans_okumalar, eşleşme dosyaları): ISC ve KOERI için yeniden dağıtım koşulları doğrulanamadı. Bu yüzden `src/veri_olcekle.py` ve `src/veri_olcekle_ek.py` ile kaynaklardan indirilir (bkz. `DATA_LICENSES.md`). Bu dosyalara bağlı betikler veriyi indirmeden çalışmaz.

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # GPU icin CUDA surumu
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Yeniden üretme

1. **Veri indir** (ISC bülteni, KOERI FDSN, USGS olay listesi; sürdürülebilir, tekrar çalıştırılabilir):
   `python src/veri_olcekle.py --max-olay 150` (ana küme, 2020-2025, M>=4,5), ek kümeler için `python src/veri_olcekle_ek.py --etiket y2010|m40|y2000|y2026 ...`, ardından `python src/kapsam_ve_bolme.py`.
2. **Eğit:** `python src/egitim_crnn.py --model crnn|phasenet-stead --epok 30 --pos-agirlik 20 --secim f1 --ad <ad>` (tur betikleri: `src/tur2_egitim.sh`, `src/tur3_egitim.sh`). Eşikler ve kontrol noktaları yalnızca doğrulama verisiyle seçilir.
3. **Dondur:** `src/tur2_dondur.py`, `src/tur3_dondur.py` (modeller ve eşikler `sonuclar/tur2|tur3/final_modeller.json` içine yazılır, SHA-256 özetleri `checkpoint_sha256.txt`).
4. **Tek kilitli değerlendirme:** `python src/final_2026.py` (tur 1), `python src/final_t35.py` (tur 2), `python src/final_t3.py` (tur 3). Her biri ilk çalıştırmada bir kilit dosyası (`sonuclar/final_*_KILIT`) yazar ve ikinci kez çalışmayı reddeder. Kilit dosyaları depoda yoktur.
5. **Demo:** `bash demo_baslat.sh` (panel: http://localhost:8501, API: http://localhost:8000/docs). Örnek kayıtlar `veri/mseed/` altından yüklenir; veri indirilmeden panel boş açılır.
6. **Testler:** `.venv/bin/python -m pytest -q` (depo kökünden).

## Veri ve lisans

Kod ve eğitilmiş ağırlıklar MIT lisanslıdır (`LICENSE`). Veri depoda yoktur; kaynaklar kendi koşullarına tabidir (`DATA_LICENSES.md`).

## Yapay zekâ kullanımı

Bu çalışmada Anthropic firmasının Claude (Claude Code) aracından şu aşamalarda destekleyici olarak yararlanılmıştır: (i) önceki araştırma önerilerinin ders kurallarına göre yeniden yapılandırılması ve rapor taslağının hazırlanması; (ii) UML, veri akış ve ER diyagramlarının PlantUML/Graphviz kaynak dosyalarının hazırlanması; (iii) CRNN prototipi ve grafik kodlarının yazılması ve hata ayıklama. Ön deneme sonuçlarındaki tüm sayılar, çalıştırılan kodun ürettiği CSV dosyalarından otomatik olarak alınmıştır. Yapay zekâ ile üretilen içerik, kod ve sonuçlar tarafımdan gözden geçirilmiştir. Raporun bilimsel doğruluğu ve akademik sorumluluğu öğrenciye aittir.

## Katkı ve teşekkür

Projenin temelindeki araştırma önerisi (TÜBİTAK 2209-A / İstanbul Ticaret Üniversitesi BAP), Burak Can Tarhan, Hayrunnisa Açıkgöz ve Öğr. Gör. Dr. Dilara İçkecan tarafından birlikte hazırlanmıştır.

---

## English

Comparison of deep-learning phase pickers (a custom 357,571-parameter CRNN, PhaseNet and EQTransformer from SeisBench, a fine-tuned PhaseNet) for P/S arrival picking on Turkish seismic records, plus a decision-support prototype (FastAPI + SQLite + Streamlit analyst panel). Istanbul Ticaret University, Computer Engineering, IT Design Project 2026-2027.

### Honest summary of results

All numbers come from the CSV files in `sonuclar/`. Each round was evaluated once on a frozen model set with a lock file.

- **Hypothesis H3 (the CRNN beats fine-tuned PhaseNet and the ready models) is not supported.**
- **The CRNN was not better than the fine-tuned PhaseNet.** Round 1 (54 events): F1 difference P +0.004 [-0.018, 0.026], S -0.019 [-0.066, 0.034].
- **Round 2** (new untouched test set): the first CRNN was below PhaseNet-stead on S by -0.089 [-0.117, -0.061]; the S-weighted CRNN narrowed the gap but stayed below PhaseNet-stead (-0.047 [-0.074, -0.022], no multiplicity correction).
- **Round 3** (new test set, 122 events): on S there is no significant difference between the distilled CRNN and the best ready models (all CIs include zero, Holm p >= 0.62). **On P the distilled CRNN is significantly worse than EQTransformer-instance (-0.057, Holm p = 0.007) and EQTransformer-stead (-0.057, Holm p = 0.004).**
- Gains over the first CRNN (S +0.098) and over the fine-tuned PhaseNet (S +0.048) are **post hoc** and need confirmation on a new test set.
- Ensembles are **not "our CRNN"**.
- Limitations: references are ISC bulletin picks (ISK/AFAD), manual vs automatic origin unknown; KOERI (KO) waveforms only.

### Layout, setup, reproduction

See the Turkish sections above (same commands). In short: `pip install -r requirements.txt`; download data with `src/veri_olcekle.py` / `src/veri_olcekle_ek.py`; train with `src/egitim_crnn.py`; freeze with `src/tur2_dondur.py` / `src/tur3_dondur.py`; run the single locked evaluations `src/final_2026.py`, `src/final_t35.py`, `src/final_t3.py`; demo with `bash demo_baslat.sh`; tests with `python -m pytest -q`. Event catalogs and pick lists are not shipped (licence terms not verified); see `DATA_LICENSES.md`.

### AI use

The AI-use statement is given in Turkish above (section "Yapay zekâ kullanımı"), exactly as in the submitted report. Claude (Claude Code) was used as a supporting tool; the author reviewed all generated content and is responsible for it.

### Licence

Code and model weights: MIT. Data: not included, under the providers' own terms.
