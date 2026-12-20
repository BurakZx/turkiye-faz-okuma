# Model card (draft, 2026-12-18)

Draft in English for internal use; a Turkish version is needed before it goes into any deliverable.

## Models
- **CRNN-v3** (`modeller/crnn_v3.pt`, 357,571 parameters): multi-scale convolution, 3 encoder blocks, 2-layer bidirectional GRU, 3 decoder blocks with skip connections; output [noise, P, S] probability series for 30 s, 100 Hz, 3-component windows. Trained from scratch. Composite loss: weighted BCE (positive weight 20 near phases) plus a time term (local-window soft-argmax, masked when a window has no phase, 5-epoch warm-up).
- **PhaseNet-STEAD-FT-w5** (`modeller/pn_stead_ft_w5.pt`): SeisBench PhaseNet with STEAD weights fine-tuned on the same data (positive weight 5, lr 1e-4, 40 epochs). This is the fair baseline for the CRNN.
- Reference models (no training here): PhaseNet and EQTransformer with `original`, `stead` and `instance` SeisBench weights.

## Data
- Events: USGS catalog, Turkey bounding box (lat 35.5-42.5, lon 25.5-45.0), M >= 4.5, 2020-2025: 541 events (530 with reference picks).
- Reference picks: ISC bulletin (ISF text), picks reported by agencies ISK (KOERI) or AFAD; for the same station and phase ISK first, then AFAD, earliest pick. 19,891 picks (12,240 P, 7,651 S); 7,498 ISK, 12,393 AFAD.
- Waveforms: KOERI FDSN only (HH?, BH?, EH?), 95 s per station. Only 4,090 picks (21%) have a waveform (2,914 P, 1,176 S): AFAD-only stations have no waveform source yet.
- Split by event in time order, 70/15/15: train 379 events, val 81, test 81 (`sonuclar/olcek_bolme.csv`). Traces actually used: train 1,445, val 229, test 484.
- Regions (coarse boxes): Aegean/West 199 events, East Anatolia incl. East Anatolian Fault 242, Marmara 11, North Anatolia 9, other 80.

## Evaluation protocol
- Match: model pick to reference at the same station and phase, tolerance P 0.5 s, S 1.0 s; precision, recall, F1, MAE. FP are counted only at stations that have a reference for that phase (flatters precision).
- Per-phase probability thresholds chosen on the validation split, then applied to test; 95% CIs by bootstrap over test events (65 events, 1000 resamples).

## Results (test, val-chosen thresholds; `sonuclar/ci_valesik_f1.csv`)
- P F1 [CI]: EQT-instance 0.748 [0.67, 0.82]; PhaseNet-instance 0.712; CRNN-v3 0.709 [0.63, 0.77]; EQT-stead 0.708; FT-w5 0.706 [0.64, 0.76]; PhaseNet-stead 0.690.
- S F1 [CI]: PhaseNet-instance 0.761 [0.69, 0.84]; FT-w5 0.726 [0.66, 0.82]; PhaseNet-stead 0.718; CRNN-v3 0.689 [0.61, 0.79].
- CRNN-v3 vs FT-w5: P -0.002 [-0.021, +0.026], S -0.035 [-0.088, +0.018]. No statistically supported difference; the CRNN does not beat the baselines (hypothesis H3 not supported).
- Timing: P error about 0.17 s MAE; S about 0.27-0.34 s. Pooled S bias is small (about +0.05 s) but varies by event (-0.62 to +0.22 s).
- S recall falls with distance (0.81 at 0-50 km to 0.26 beyond 150 km); Sn picks are the hardest (recall 0.32).

## Reference quality (automatic STA/LTA onset check, `sonuclar/referans_qa_ozet.csv`)
- About 90% of the reference picks with a waveform show a clear onset at the stated time (P 90.7%, S 89.6%); weakest: Pn/Pb/Sn/Sb and stations beyond 150 km (81%). Heuristic, not ground truth.
- Sensitivity: evaluating only on references that pass the check raises P F1 by about 0.03-0.05 for every model and S F1 by up to 0.04, but ranking and paired differences stay the same (`ci_valesik_f1_qa.csv`).

## False picks on pure noise (`sonuclar/gurultu_yanlis_alarm.csv`)
- 249 held-out pre-event noise records (20.8 h, unscreened for small earthquakes, so upper bounds), each model at its validation-chosen thresholds. False P / S picks per hour:
  - CRNN-v3 0.7 / 3.2; CRNN-v3 trained with noise 2.4 / 1.8; PhaseNet-STEAD fine-tuned (w5) 1.9 / 4.2; fine-tuned with noise 2.1 / 1.5.
  - Pretrained: PhaseNet original 5.9 / 11.5, stead 4.8 / 4.3, instance 4.0 / 7.7; EQTransformer original 3.0 / 3.6, stead 2.6 / 4.3, instance 3.9 / 6.1.
- **These numbers belong to the design-phase models (CRNN-v3, PhaseNet-w5), not to the final frozen models.** The earlier statement that models trained on KOERI data produce fewer false picks than pretrained ones is NOT confirmed for the final models; see the next section.
- Counts are small (a few dozen picks); this is a descriptive comparison, not a significance test.


## False picks on pure noise, final frozen models (`sonuclar/gurultu_yanlis_alarm_final_grup.csv`)
- Same protocol (each model at its validation-chosen thresholds; final models averaged over 3 seeds). Sets: 249 records (20,8 h, earlier protocol) and 699 records (58,5 h). Records may contain small earthquakes, so values are upper bounds. False P / S picks per hour:
  - 249 records: final CRNN 2,0 / 3,3; final fine-tuned PhaseNet 5,6 / 9,0; six pretrained models P 2,2-6,0, S 2,5-9,8.
  - 699 records: final CRNN 6,2 / 12,6; final fine-tuned PhaseNet 11,6 / 19,9; pretrained P 8,8-19,2, S 13,0-32,0.
- Reading: the final CRNN is in the lower half of the pretrained range; the final fine-tuned PhaseNet is at the upper end. No claim that KOERI-trained models are quieter. A screened set (records where at least 3 of the 6 pretrained models pick with p >= 0.5 removed, 318 of 699) is biased in favour of the pretrained models and is only a sensitivity check. Descriptive, not a significance test.

## Error analysis (validation data, `sonuclar/hata_analizi_ozet.csv`)
- Recall falls with distance (S: 0,90 at 0-50 km to 0,51 beyond 150 km for the CRNN; fine-tuned PhaseNet 0,93 to 0,56) and with SNR (CRNN P 0,39 for SNR < 2 vs 0,78 for SNR > 8). Magnitude has a small effect. The 2026 test set was not used here.

## Seed variance (test F1, val-chosen thresholds on the coarse grid 0.05/0.1/0.15/0.2/0.3/0.5/0.7)
- FT-w5, seeds 42/1/2: P 0.706/0.708/0.697, S 0.726/0.709/0.709 (spread about 0.01).
- CRNN-v3, seeds 42/1/2: P 0.652/0.685/0.645, S 0.683/0.687/0.635 to 0.701 (S for seed 2 depends on a tie between thresholds 0.2 and 0.3 on val). Spread about 0.04 P and 0.03-0.06 S, so the CRNN is less stable than the fine-tuned PhaseNet. The headline CRNN numbers above (0.709 / 0.689) used a finer grid and one seed; the seed-averaged coarse-grid values are lower (P about 0.66, S about 0.67).

## Calibration
- Design-phase models (test): ECE CRNN-v3 P 0.20, S 0.30; FT-w5 P 0.35, S 0.52.
- **Final frozen models, validation data only** (`sonuclar/kalibrasyon_final.csv`, 3 seeds, min-max; 2026 test not used): ECE CRNN-M3f P 0,10-0,12, S 0,21-0,30; fine-tuned PhaseNet (FT-M3f) P 0,29-0,32, S 0,43-0,53. The ECE target (<= 0.05) is not met by any final model.
- 0.90 precision on validation: FT-M3f reaches it at no threshold; CRNN-M3f only at high thresholds (P 0,69-0,76 in 2 of 3 seeds, S 0,49-0,56 in 3 of 3). Measured only at stations with a reference (optimistic), not tested on 2026 data, share of picks accepted not measured.
- The service therefore keeps auto-accept off for all models; every pick goes to the analyst queue (human in the loop).

## Round 2 (2026-12-20; separate from round 1)
- Goal: close the S-phase gap. The 2026 test set is considered used up; all choices on validation data (split in two halves), result on a new never-used set (t35: ISC, Turkey, M 3.5-3.99, 2010-2026; 230 events, 1.537 P and 530 S picks) in one evaluation. Plan: `IKINCI_TUR_PLANI.md`.
- CRNN-S3 = CRNN trained with S weight 3 (3 seeds). Topluluk-B = three CRNN-S3 + three fine-tuned PhaseNet + ready PhaseNet-stead (probability average); Topluluk-C = three CRNN-S3 + three round-1 CRNN + ready PhaseNet-stead. Ensembles are NOT "the CRNN" (they contain a ready model).
- New test F1 [95% CI], S: CRNN-S3 0,723, Topluluk-B 0,774, PhaseNet-stead 0,769, EQTransformer-instance 0,764, round-1 CRNN 0,680.
- Paired S differences: Topluluk-B minus PhaseNet-stead 0,005 [-0,011; 0,020] and minus EQTransformer-instance 0,010 [-0,018; 0,038]: no significant difference found. CRNN-S3 minus round-1 CRNN 0,042 [0,024; 0,059] (significant gain) but still behind PhaseNet-stead (-0,047 [-0,074; -0,022]).
- New test, round-1 CRNN: significantly behind the fine-tuned PhaseNet on S (-0,065 [-0,093; -0,038]), PhaseNet-stead (-0,089 [-0,117; -0,061]) and EQTransformer-instance (-0,084 [-0,114; -0,054]); no significant difference to the fine-tuned PhaseNet on P. With 530 S picks (2026: 119) this strengthens "H3 not supported"; caveat: smaller earthquakes. CRNN-S3 vs fine-tuned PhaseNet on S: -0,023 [-0,045; -0,000] (borderline).
- Topluluk-B (an ensemble, not "the CRNN") vs fine-tuned PhaseNet: P 0,017 [0,006; 0,029], S 0,029 [0,011; 0,048]; no significant difference to EQTransformer-instance on either phase; vs PhaseNet-stead significant on P only.
- Limits: smaller earthquakes than 2026 (different question), no multiple-comparison correction, wide intervals.

## Intended use and limits
- Intended use: decision support for analysts on Turkish regional seismic records, 3-component, 100 Hz, local to regional distances (reference picks up to 165 km).
- Not for: early warning or real-time streaming (REST, 30 s windows), teleseismic data, automatic catalog publication without review.
- Limits: references are bulletin picks, not QA-labelled (100-pick sample exported, none labelled); the S-delay pattern may reflect reading convention; KOERI waveforms only; one seed; 131 S picks in test so CIs are wide; training windows contain no pure-noise windows; model names in the API are cosmetic.
- Reproduce: `src/veri_olcekle.py`, `kapsam_ve_bolme.py`, `faz_benchmark.py`, `egitim_crnn.py`, `ci_val_esik.py`, `kalibrasyon.py`.
