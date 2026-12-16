# COM4573 • SEMESTER PROJECT PROGRESS REPORT (Week 11) — UPDATED DRAFT

Copy each field below into the official Week 11 Progress Report form. All metrics below come directly from our validation-tuned, 3-seed (`42, 123, 777`) evaluation (`src/run_full_experiments.py`) on held-out test partitions (`n = 5,625` per seed).

---

**Student No. / Name & Surname:** `22290085 / Hasan Gülmez`

**Project Title:** `Tactical Communication Line RF Jamming Type Classification Using Deep Neural Networks and Conventional Machine Learning`

---

### 1. Project objective
This project classifies baseband RF communication frames into five operational jamming states—Clean Signal, Barrage Jamming, Single-Tone Jamming, Pulse Jamming, and Chirp Jamming—across Signal-to-Noise Ratios (SNR) from -10 dB to +18 dB. It evaluates a 1D-CNN and a raw-input Control MLP on raw 2×128 I/Q tensors alongside a feature-based Deep MLP, Random Forest, and RBF-kernel SVM on handcrafted spectral/statistical features to isolate architecture and representation effects.

---

### 2. Dataset and preparation
- **Status:** Dataset generation, L2 normalization, 8-feature extraction, and waveform-seed grouped splitting are **completed and verified** (`tests/test_pipeline.py` passes). Our reproducible 5-class synthetic I/Q dataset contains `37,500` frames (`5 classes × 15 SNR steps [-10..+18 dB, step 2 dB] × 500 independent waveform seeds`, `JSR = +3 dB`, BPSK carrier in AWGN). External cross-validation on the Zenodo GNSS I/Q archive (`https://zenodo.org/records/4629684`, `1.9 GB`) remains **pending** manual browser download (CLI fetch returned HTTP 403).
- **Inputs & Target:** Dual representation: (1) L2-normalized `2×128` raw I/Q tensors (`||x||_2 = 1`), and (2) 8 handcrafted features (`mean_power`, `envelope_variance`, `spectral_centroid`, `spectral_flatness`, `spectral_kurtosis`, `spectral_skewness`, `crest_factor`, `inst_freq_variance`). Target: 5 balanced classes (`7,500` frames/class).
- **Preprocessing & Split (Ready):** `StandardScaler` is fitted strictly on the training split only. Data is split **70% train (26,250) / 15% validation (5,625) / 15% test (5,625)** grouped strictly by `group_id` (base waveform seed) and stratified by class and SNR, eliminating cross-partition leakage.

---

### 3. Models and implementation
- **ANN 1 (`1D-CNN on Raw I/Q`) — Completed & Tuned:** Input `(2×128)` → 3 `Conv1d` blocks (`32, 64, 128` filters, `k=3`, `ReLU`, `BatchNorm1d`, `MaxPool1d(2)` on first two blocks) → `AdaptiveAvgPool1d(1)` → `Dense(64, ReLU)` → `Dropout(0.4)` → `Linear(5)` (`40,165` params; Adam `lr=1e-3`, `weight_decay=5e-4` tuned on validation, `ReduceLROnPlateau`, early stopping).
- **ANN 2 (`Control MLP on Raw I/Q`) — Completed:** Flattened `(1×256)` → `Dense(256, ReLU)` → `Dropout(0.3)` → `Dense(128, ReLU)` → `Dense(64, ReLU)` → `Linear(5)` (`107,269` params).
- **ANN 3 (`Deep MLP on Handcrafted Features`) — Completed:** `8` features → `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(64, ReLU)` → `Dense(32, ReLU)` → `Linear(5)` (`11,653` params).
- **Conventional ML (`Random Forest` & `RBF-SVM`) — Completed & Tuned:** `RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1)` and `SVC(kernel='rbf', C=25.0, gamma=0.25)` tuned on validation Macro-F1 and evaluated on identical splits.

---

### 4. Work completed so far
In response to instructor feedback, we: (1) added `Control MLP (Raw I/Q)` to isolate CNN convolutional architecture from raw-vs-handcrafted input representation, (2) enforced strict waveform-seed grouped splitting (`group_id`) and verified zero leakage via automated unit tests and a leakage ablation experiment, (3) performed validation-only hyperparameter tuning, and (4) ran 3-seed evaluations (`42, 123, 777`) reporting per-SNR Macro-F1, per-class recall at every 2 dB step, confusion matrices, parameter counts, and inference latency (`notebooks/COM4573_RF_Jamming_Analysis.ipynb`).

---

### 5. Preliminary evaluation
Held-out test set results (`n = 5,625`, **mean ± SD across 3 seeds**):

| Model | Params | Accuracy | Macro-F1 | F1 @ -10 dB | F1 @ 0 dB | F1 @ +18 dB | Infer (ms/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D-CNN (Raw I/Q)** | 40,165 | 0.8274 ± 0.0093 | 0.8296 ± 0.0099 | 0.2793 | 0.8963 | 0.9724 | 8.53 |
| **Control MLP (Raw I/Q)** | 107,269 | 0.2567 ± 0.0105 | 0.2482 ± 0.0084 | 0.1985 | 0.2488 | 0.2627 | 2.20 |
| **Deep MLP (Features)** | 11,653 | **0.8741 ± 0.0024** | **0.8745 ± 0.0022** | 0.4913 | **0.9592** | 0.9893 | **1.90** |
| **Random Forest (200)** | N/A | 0.8643 ± 0.0077 | 0.8649 ± 0.0074 | 0.5381 | 0.9401 | 0.9805 | 4.83 |
| **SVM (RBF Kernel)** | N/A | 0.8720 ± 0.0026 | 0.8723 ± 0.0028 | **0.5588** | 0.9546 | **0.9938** | 131.67 |

**Brief interpretation & leakage ablation:**
- **Architecture effect & leakage proof:** On raw I/Q under honest seed-grouped splits, `Control MLP` fails completely (`0.2482` Macro-F1) due to phase memorization—yet under a naive random frame split (`100%` test-seed overlap), `Control MLP` inflates to `0.7932` (+54.5 pp artificial inflation!). `1D-CNN` learns shift-equivariant local patterns and generalizes (`0.8296` overall, `0.9724` at `+18 dB`).
- **Representation & efficiency:** `Deep MLP (Features)` achieves the highest overall Macro-F1 (`0.8745 ± 0.0022`) and fastest inference (`1.90 ms / 1k frames`, ~69× faster than RBF-SVM's `131.67 ms`), while `SVM` and `Random Forest` retain slight advantages at `-10 dB`. Below `-4 dB`, `Clean` signals collapse into `Barrage` predictions because thermal noise exceeds signal power by 2.5–10×.

---

### 6. Challenges and next steps
- **Current difficulties:** (1) Zenodo (`zenodo.org/records/4629684`, `1.9 GB`) blocked automated CLI fetching (HTTP 403) and uses 6 GNSS jammer labels rather than our 5-class tactical taxonomy; (2) separating `Clean` vs. `Barrage` below `-4 dB` remains physically noise-limited under AWGN.
- **Remaining tasks before final poster:**
  1. Optionally download Zenodo `Raw_IQ_Dataset.zip` manually in browser to run an external real-capture generalization check (or explicitly document synthetic-to-field boundaries).
  2. Test a wider-kernel `1D-CNN` ablation (`k=5/7`) to close the negative-SNR gap with handcrafted features.
  3. Finalize the conference-style poster using our 300 DPI plots and error-analysis tables.

---

### Code / notebook link
- GitHub Repository: `https://github.com/HasanGulmezz/RF-Jaming`
- Executed Analysis Notebook: `https://github.com/HasanGulmezz/RF-Jaming/blob/main/notebooks/COM4573_RF_Jamming_Analysis.ipynb`
