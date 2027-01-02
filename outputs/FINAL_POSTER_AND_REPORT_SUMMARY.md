# COM4573 • Final Poster & Report Reference Summary
> **Older results.** This file belongs to the first experiment, in which only the feature models had access to the signal power. The final report and poster use `outputs/power_matched/summary.md`.

**Project:** Tactical Communication Line RF Jamming Type Classification Using Deep Neural Networks and Conventional Machine Learning  
**Student:** Hasan Gülmez (22290085)

---

## 1. Key Final Tables (3 Seeds: `42, 123, 777`, Test `n = 5,625` per seed)

| Model | Input | Params | Accuracy (Mean ± SD) | Macro-F1 (Mean ± SD) | F1 @ -10 dB | F1 @ 0 dB | F1 @ +18 dB | Train Time (s) | Infer (ms / 1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D-CNN** | Raw `2×128` I/Q | 40,165 | 0.8274 ± 0.0093 | 0.8296 ± 0.0099 | 0.2793 | 0.8963 | 0.9724 | 45.22 | 8.53 |
| **Control MLP** | Raw `1×256` I/Q | 107,269 | 0.2567 ± 0.0105 | 0.2482 ± 0.0084 | 0.1985 | 0.2488 | 0.2627 | 4.53 | 2.20 |
| **Deep MLP** | 8 Features | 11,653 | **0.8741 ± 0.0024** | **0.8745 ± 0.0022** | 0.4913 | **0.9592** | 0.9893 | 21.87 | **1.90** |
| **Random Forest** | 8 Features | N/A | 0.8643 ± 0.0077 | 0.8649 ± 0.0074 | 0.5381 | 0.9401 | 0.9805 | **0.83** | 4.83 |
| **SVM (RBF)** | 8 Features | N/A | 0.8720 ± 0.0026 | 0.8723 ± 0.0028 | **0.5588** | 0.9546 | **0.9938** | 2.34 | 131.67 |

## 2. Data Leakage Ablation (Seed 42)
- **Waveform-Seed Grouped Split (0% seed overlap):** `1D-CNN` = `0.8296` Macro-F1 (3-seed mean); `Control MLP` = `0.2482` Macro-F1.
- **Naive Random Frame Split (100% test-seed overlap):** `1D-CNN` = `0.8420` Macro-F1; `Control MLP` = **`0.7932`** Macro-F1 (`+54.5` percentage points of leakage inflation!).
- **Takeaway:** Without waveform-seed grouping, a dense MLP appears to perform well (~79% F1) solely by memorizing training carrier phases/seeds.

## 3. Random Forest Feature Importance (Mean ± SD over 3 Seeds)
1. `mean_power`: `0.2101 ± 0.0015`
2. `spectral_skewness`: `0.1865 ± 0.0064`
3. `spectral_kurtosis`: `0.1476 ± 0.0046`
4. `envelope_variance`: `0.1247 ± 0.0007`
5. `spectral_flatness`: `0.1042 ± 0.0010`
6. `inst_freq_variance`: `0.0784 ± 0.0019`
7. `crest_factor`: `0.0780 ± 0.0025`
8. `spectral_centroid`: `0.0706 ± 0.0009`

## 4. Per-SNR Breakdown & Error Analysis
- **Severe Noise (`SNR ≤ -4 dB`):** Clean BPSK signals buried in high AWGN (`-10 dB` = 10× noise power) exhibit flat broadband spectra indistinguishable from `Barrage` noise (`1D-CNN` predicts 59/75 `Clean` as `Barrage` at `-10 dB`; `Deep MLP` predicts 63/75 `Clean` as `Barrage`). Narrowband `Single-Tone` and `Pulse` also confuse each other (`22/75` vs `15/75` for `1D-CNN`).
- **Transition Regime (`-2 dB` to `0 dB`):** Handcrafted features separate `Clean` vs `Barrage` much earlier (`Deep MLP` hits `0.9592` Macro-F1 at `0 dB`, `100%` recall on both `Clean` and `Barrage`), whereas `1D-CNN` reaches `0.8963` at `0 dB` and `0.9636` at `+2 dB`.
- **High-SNR Regime (`+2 dB` to `+18 dB`):** All non-overfitting models exceed `0.95` Macro-F1, peaking at `0.9724` (`1D-CNN`), `0.9893` (`Deep MLP`), and `0.9938` (`RBF-SVM`) at `+18 dB`.

## 5. Poster Figures (300 DPI, Ready for Layout)
- `outputs/poster_snr_vs_macro_f1_multiseed.png`
- `outputs/poster_per_class_recall_vs_snr.png`
- `outputs/poster_confusion_matrices.png`
- `outputs/poster_leakage_and_features.png`
- `outputs/poster_ann_training_curves.png`

## 6. Limitations
1. Synthetic AWGN propagation assumptions neglect multipath Rayleigh/Rician fading, Doppler shifts from mobile tactical nodes, and RF hardware impairments (I/Q imbalance, PA nonlinearity).
2. Fixed Jamming-to-Signal Ratio (`JSR = +3 dB`) does not cover weak-jammer (`JSR < 0 dB`) or extreme-power (`JSR ≥ +10 dB`) saturation scenarios.
3. Domain transfer from synthetic signals to field-captured SDR recordings (such as Zenodo `4629684` GNSS captures) requires external validation before tactical deployment.
