# Power-matched benchmark

Seeds [42, 123, 777]; every setting chosen on that seed's own validation split. Mean ± SD over seeds on the test split.

| Input | Model | Accuracy | Macro-F1 | F1 at −10 dB | F1 at 0 dB | F1 at +18 dB | Clean recall at −4 dB |
|---|---|---|---|---|---|---|---|
| no_power | CNN | 0.833 ± 0.010 | 0.836 ± 0.011 | 0.277 ± 0.032 | 0.909 ± 0.009 | 0.978 ± 0.018 | 0.009 ± 0.008 |
| no_power | ControlMLP | 0.266 ± 0.007 | 0.255 ± 0.001 | 0.208 ± 0.033 | 0.242 ± 0.004 | 0.269 ± 0.003 | 0.307 ± 0.061 |
| no_power | DeepMLP | 0.818 ± 0.003 | 0.822 ± 0.004 | 0.327 ± 0.021 | 0.848 ± 0.013 | 0.974 ± 0.006 | 0.004 ± 0.008 |
| no_power | RF | 0.802 ± 0.004 | 0.805 ± 0.004 | 0.317 ± 0.028 | 0.804 ± 0.019 | 0.968 ± 0.012 | 0.013 ± 0.013 |
| no_power | SVM | 0.819 ± 0.006 | 0.823 ± 0.006 | 0.315 ± 0.025 | 0.841 ± 0.013 | 0.980 ± 0.006 | 0.000 ± 0.000 |
| with_power | CNN | 0.861 ± 0.010 | 0.861 ± 0.010 | 0.331 ± 0.008 | 0.980 ± 0.014 | 0.988 ± 0.004 | 0.004 ± 0.008 |
| with_power | ControlMLP | 0.333 ± 0.003 | 0.310 ± 0.008 | 0.086 ± 0.025 | 0.345 ± 0.034 | 0.317 ± 0.020 | 0.004 ± 0.008 |
| with_power | DeepMLP | 0.879 ± 0.003 | 0.879 ± 0.002 | 0.543 ± 0.013 | 0.961 ± 0.003 | 0.991 ± 0.007 | 0.000 ± 0.000 |
| with_power | RF | 0.864 ± 0.007 | 0.864 ± 0.007 | 0.544 ± 0.036 | 0.941 ± 0.002 | 0.979 ± 0.003 | 0.000 ± 0.000 |
| with_power | SVM | 0.872 ± 0.002 | 0.872 ± 0.002 | 0.530 ± 0.034 | 0.957 ± 0.011 | 0.993 ± 0.004 | 0.000 ± 0.000 |
| power_only | RF | 0.346 ± 0.004 | 0.347 ± 0.004 | 0.272 ± 0.004 | 0.400 ± 0.015 | 0.383 ± 0.036 | 0.000 ± 0.000 |
| no_power (random split) | CNN | 0.840 ± 0.003 | 0.843 ± 0.003 | 0.267 ± 0.013 | 0.913 ± 0.013 | 0.987 ± 0.012 | 0.000 ± 0.000 |
| no_power (random split) | ControlMLP | 0.789 ± 0.013 | 0.793 ± 0.014 | 0.333 ± 0.023 | 0.838 ± 0.010 | 0.924 ± 0.035 | 0.311 ± 0.111 |

## Differences in macro-F1

95% intervals resample whole test waveforms. An interval that contains 0 supports no ranking.

| Comparison | Seed 42 | Seed 123 | Seed 777 |
|---|---|---|---|
| no_power: CNN minus ControlMLP | +0.583 [+0.553, +0.612] | +0.569 [+0.538, +0.600] | +0.591 [+0.562, +0.621] |
| no_power: CNN minus DeepMLP | +0.013 [-0.000, +0.027] | +0.004 [-0.012, +0.019] | +0.024 [+0.011, +0.038] |
| no_power: CNN minus RF | +0.034 [+0.019, +0.049] | +0.015 [-0.003, +0.032] | +0.043 [+0.028, +0.058] |
| no_power: CNN minus SVM | +0.010 [-0.002, +0.023] | +0.004 [-0.012, +0.019] | +0.025 [+0.012, +0.038] |
| with_power: CNN minus ControlMLP | +0.555 [+0.536, +0.574] | +0.530 [+0.507, +0.553] | +0.565 [+0.551, +0.580] |
| with_power: CNN minus DeepMLP | -0.014 [-0.026, -0.004] | -0.031 [-0.045, -0.018] | -0.010 [-0.021, +0.001] |
| with_power: CNN minus RF | +0.004 [-0.009, +0.017] | -0.022 [-0.038, -0.007] | +0.007 [-0.007, +0.021] |
| with_power: CNN minus SVM | -0.012 [-0.024, -0.002] | -0.020 [-0.034, -0.007] | -0.001 [-0.013, +0.012] |
| CNN: with_power minus no_power | +0.023 [+0.014, +0.031] | +0.027 [+0.016, +0.038] | +0.025 [+0.017, +0.034] |
| ControlMLP: with_power minus no_power | +0.051 [+0.022, +0.078] | +0.065 [+0.035, +0.095] | +0.051 [+0.022, +0.082] |
| DeepMLP: with_power minus no_power | +0.050 [+0.041, +0.060] | +0.061 [+0.050, +0.074] | +0.060 [+0.052, +0.069] |
| RF: with_power minus no_power | +0.052 [+0.043, +0.062] | +0.063 [+0.054, +0.074] | +0.062 [+0.054, +0.070] |
| SVM: with_power minus no_power | +0.045 [+0.037, +0.054] | +0.050 [+0.041, +0.060] | +0.052 [+0.043, +0.060] |

## Chosen settings

| Input | Model | Seed | Setting | Tried | Still on the edge | Best epoch / epochs run |
|---|---|---|---|---|---|---|
| no_power (random split) | CNN | 42 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 1 | no | 12 / 27 |
| no_power (random split) | CNN | 123 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 1 | no | 13 / 28 |
| no_power (random split) | CNN | 777 | {'lr': 0.001, 'wd': 0.002, 'dropout': 0.4} | 1 | no | 24 / 39 |
| no_power (random split) | ControlMLP | 42 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.6} | 1 | no | 15 / 30 |
| no_power (random split) | ControlMLP | 123 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.3} | 1 | no | 6 / 21 |
| no_power (random split) | ControlMLP | 777 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.3} | 1 | no | 6 / 21 |
| no_power | CNN | 42 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 8 | no | 10 / 25 |
| no_power | CNN | 123 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 8 | no | 12 / 27 |
| no_power | CNN | 777 | {'lr': 0.001, 'wd': 0.002, 'dropout': 0.4} | 8 | no | 14 / 29 |
| no_power | ControlMLP | 42 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.6} | 8 | no | 1 / 16 |
| no_power | ControlMLP | 123 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.3} | 8 | no | 1 / 16 |
| no_power | ControlMLP | 777 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.3} | 8 | no | 1 / 16 |
| no_power | DeepMLP | 42 | {'lr': 0.003, 'wd': 0.0, 'dropout': 0.3} | 8 | no | 44 / 59 |
| no_power | DeepMLP | 123 | {'lr': 0.003, 'wd': 0.0001, 'dropout': 0.3} | 8 | no | 47 / 62 |
| no_power | DeepMLP | 777 | {'lr': 0.003, 'wd': 0.0001, 'dropout': 0.3} | 8 | no | 58 / 73 |
| no_power | RF | 42 | {'max_depth': 16, 'min_samples_leaf': 4} | 8 | no |  |
| no_power | RF | 123 | {'max_depth': 16, 'min_samples_leaf': 2} | 8 | no |  |
| no_power | RF | 777 | {'max_depth': None, 'min_samples_leaf': 1} | 8 | no |  |
| no_power | SVM | 42 | {'C': 400.0, 'gamma': 0.05} | 28 | no |  |
| no_power | SVM | 123 | {'C': 25.0, 'gamma': 0.1} | 23 | no |  |
| no_power | SVM | 777 | {'C': 400.0, 'gamma': 0.05} | 28 | no |  |
| power_only | RF | 42 | {'max_depth': None, 'min_samples_leaf': 128} | 3 | min_samples_leaf |  |
| power_only | RF | 123 | {'max_depth': None, 'min_samples_leaf': 128} | 3 | min_samples_leaf |  |
| power_only | RF | 777 | {'max_depth': None, 'min_samples_leaf': 128} | 3 | min_samples_leaf |  |
| with_power | CNN | 42 | {'lr': 0.001, 'wd': 0.002, 'dropout': 0.4} | 8 | no | 26 / 41 |
| with_power | CNN | 123 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 8 | no | 16 / 31 |
| with_power | CNN | 777 | {'lr': 0.001, 'wd': 0.0005, 'dropout': 0.4} | 8 | no | 18 / 33 |
| with_power | ControlMLP | 42 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.3} | 8 | no | 1 / 16 |
| with_power | ControlMLP | 123 | {'lr': 0.001, 'wd': 0.0, 'dropout': 0.6} | 8 | no | 1 / 16 |
| with_power | ControlMLP | 777 | {'lr': 0.001, 'wd': 0.001, 'dropout': 0.6} | 8 | no | 4 / 19 |
| with_power | DeepMLP | 42 | {'lr': 0.003, 'wd': 0.0001, 'dropout': 0.1} | 8 | no | 55 / 70 |
| with_power | DeepMLP | 123 | {'lr': 0.001, 'wd': 0.0001, 'dropout': 0.3} | 8 | no | 60 / 75 |
| with_power | DeepMLP | 777 | {'lr': 0.003, 'wd': 0.0001, 'dropout': 0.3} | 8 | no | 45 / 60 |
| with_power | RF | 42 | {'max_depth': None, 'min_samples_leaf': 1} | 8 | no |  |
| with_power | RF | 123 | {'max_depth': 16, 'min_samples_leaf': 1} | 8 | no |  |
| with_power | RF | 777 | {'max_depth': None, 'min_samples_leaf': 1} | 8 | no |  |
| with_power | SVM | 42 | {'C': 400.0, 'gamma': 0.1} | 25 | no |  |
| with_power | SVM | 123 | {'C': 100.0, 'gamma': 0.1} | 23 | no |  |
| with_power | SVM | 777 | {'C': 25.0, 'gamma': 0.25} | 20 | no |  |
