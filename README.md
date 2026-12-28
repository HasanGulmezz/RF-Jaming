# COM4573 — Tactical RF Jamming Type Classification

Reproducible codebase for **COM4573 • Artificial Neural Networks** semester project (**22290085 — Hasan Gülmez**).

## Project Structure
- `src/dataset.py`: Generates the 5-class synthetic RF baseband I/Q benchmark (`2×128`, 15 SNR levels `-10 dB` to `+18 dB` step `2 dB`, `JSR = +3 dB`, 37,500 frames) with waveform-seed grouping and leakage-free `70/15/15` split.
- `src/features.py`: Per-frame unit-energy L2 normalization (`||x||_2 = 1`) and 8 handcrafted spectral/statistical features (`mean_power`, `envelope_variance`, `spectral_centroid`, `spectral_flatness`, `spectral_kurtosis`, `spectral_skewness`, `crest_factor`, `inst_freq_variance`).
- `src/models.py`: PyTorch architectures `RFJammingCNN1D`, `RawIQControlMLP`, and `FeatureDeepMLP`.
- `src/train_and_eval.py`: Single-seed baseline runner.
- `src/run_full_experiments.py`: Validation-only hyperparameter tuning + 3-seed evaluation (`42, 123, 777`) + parameter/latency benchmarking + data-leakage ablation (`Seed-Grouped` vs. `Naive Random`).
- `src/generate_poster_artifacts.py`: Generates 300 DPI poster figures and per-SNR/per-class breakdown tables.
- `run_power_matched_benchmark.py`: Second experiment, used in the final report and poster. Runs all five models with and without the mean signal power, tunes each one on every seed's own validation split (`42, 123, 777`) and gives 95% bootstrap intervals for the differences. `--leakage` adds the comparison of the waveform split with a random split.
- `clean_vs_barrage_check.py`: Checks why clean and barrage frames cannot be told apart at `-4 dB` SNR and below.
- `outputs/power_matched/summary.md`: Results of the full run of the second experiment (354 trainings).
- `tests/test_pipeline.py`: Sanity tests verifying zero group overlap across splits, L2 unit energy, and finite non-constant features.
- `notebooks/COM4573_RF_Jamming_Analysis.ipynb`: Self-contained executed notebook with tables and visualizations.

## Reproduce Everything
```bash
.venv/bin/python tests/test_pipeline.py
.venv/bin/python src/run_full_experiments.py
.venv/bin/python src/generate_poster_artifacts.py
```

### Power-matched benchmark (final report)
In the first experiment only the feature models had access to the signal power. This run gives it to all models or to none, so its numbers replace the first ranking in the final report.
```bash
.venv/bin/python run_power_matched_benchmark.py --smoke     # quick check of the pipeline
.venv/bin/python run_power_matched_benchmark.py --leakage   # full run, about 80 minutes on 4 CPU cores
.venv/bin/python clean_vs_barrage_check.py
```
The full run writes `summary.md`, `results.json` and the test predictions of every training to `outputs/power_matched/`. If it is interrupted, the same command continues where it stopped. Small differences are possible on other hardware or with other library versions.
