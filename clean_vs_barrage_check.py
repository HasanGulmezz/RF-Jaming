#!/usr/bin/env python3
"""Can a clean frame with noise power N be told from a barrage frame with noise power N - J?

Barrage jamming is white Gaussian noise, like the receiver noise, so for N >= J (SNR of -4 dB and
below at a JSR of +3 dB) the two should look the same. A random forest with all eight features has to
separate 4,000 new frames of each kind (5-fold cross-validation). Takes about 30 s.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from features import extract_handcrafted_features  # noqa: E402

FS, LEN, J, COUNT = 1e7, 128, 10 ** 0.3, 4000


def frames(jammed, noise, rng):
    t, out = np.arange(LEN) / FS, []
    for _ in range(COUNT):
        sps = int(rng.choice([4, 8, 16]))
        s = np.repeat(rng.choice([-1.0, 1.0], size=int(np.ceil(LEN / sps)) + 1), sps)[:LEN]
        s = s * np.exp(1j * (2 * np.pi * rng.uniform(-0.08, 0.08) * FS * t + rng.uniform(0, 2 * np.pi)))
        j = 0
        if jammed:
            j = rng.standard_normal(LEN) + 1j * rng.standard_normal(LEN)
            j = j * np.sqrt(J / np.mean(np.abs(j) ** 2))
        w = np.sqrt(noise / 2) * (rng.standard_normal(LEN) + 1j * rng.standard_normal(LEN))
        out.append(s + j + w)
    return np.array(out)


def accuracy(a, b):
    x = np.concatenate([a, b])
    f = extract_handcrafted_features(np.stack([x.real, x.imag], 1).astype(np.float32))
    y = np.repeat([0, 1], COUNT)
    forest = RandomForestClassifier(200, min_samples_leaf=20, n_jobs=-1, random_state=0)
    return (cross_val_predict(forest, f, y, cv=5) == y).mean()


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for snr in (-4, -6, -8, -10):
        n = 10 ** (-snr / 10)
        clean = frames(False, n, rng)
        same_noise, same_snr = frames(True, n - J, rng), frames(True, n, rng)
        print(f"clean at {snr} dB against barrage at {-10 * np.log10(n - J):+.1f} dB: accuracy {accuracy(clean, same_noise):.3f} "
              f"(guess 0.500); against barrage at {snr} dB: {accuracy(clean, same_snr):.3f}")
