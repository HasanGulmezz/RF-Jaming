"""Feature extraction and preprocessing helpers for raw I/Q RF jamming frames."""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.stats import kurtosis, skew

FEATURE_NAMES: List[str] = [
    "mean_power",
    "envelope_variance",
    "spectral_centroid",
    "spectral_flatness",
    "spectral_kurtosis",
    "spectral_skewness",
    "crest_factor",
    "inst_freq_variance",
]


def l2_normalize_iq(iq: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply per-frame unit-energy L2 normalization (||x||_2 = 1) on (N, 2, T) tensors."""
    norms = np.linalg.norm(iq.reshape(iq.shape[0], -1), axis=1, keepdims=True)
    norms = np.maximum(norms, eps).reshape(-1, 1, 1)
    return (iq / norms).astype(np.float32)


def extract_handcrafted_features(iq_raw: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Extract the 8 spectral and higher-order statistical features from (N, 2, T) I/Q frames.

    Features:
      0. mean_power: Mean instantaneous power E[|z|^2]
      1. envelope_variance: Variance of normalized instantaneous amplitude |z| / mean(|z|)
      2. spectral_centroid: Normalized power-weighted center frequency in [-0.5, 0.5]
      3. spectral_flatness: Geometric mean / arithmetic mean of PSD (Wiener entropy)
      4. spectral_kurtosis: Kurtosis of the normalized power spectral density
      5. spectral_skewness: Skewness of the normalized power spectral density
      6. crest_factor: Peak amplitude divided by RMS amplitude
      7. inst_freq_variance: Variance of instantaneous phase derivative d(phi)/dn
    """
    z = iq_raw[:, 0, :].astype(np.float64) + 1j * iq_raw[:, 1, :].astype(np.float64)
    n_samples, frame_len = z.shape

    amp = np.abs(z)
    power = amp ** 2

    # 0. Mean signal power
    mean_power = np.mean(power, axis=1)

    # 1. Instantaneous amplitude envelope variance (scale-normalized)
    amp_norm = amp / (np.mean(amp, axis=1, keepdims=True) + eps)
    envelope_variance = np.var(amp_norm, axis=1)

    # Power Spectral Density via centered FFT
    fft_vals = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    psd = np.abs(fft_vals) ** 2 + eps
    psd_prob = psd / np.sum(psd, axis=1, keepdims=True)
    freqs = np.fft.fftshift(np.fft.fftfreq(frame_len, d=1.0))

    # 2. Spectral centroid
    spectral_centroid = np.sum(psd_prob * freqs[None, :], axis=1)

    # 3. Spectral flatness (geometric mean / arithmetic mean of PSD)
    geo_mean = np.exp(np.mean(np.log(psd), axis=1))
    arith_mean = np.mean(psd, axis=1)
    spectral_flatness = geo_mean / (arith_mean + eps)

    # 4 & 5. Spectral kurtosis and skewness of PSD magnitude distribution
    spectral_kurtosis = kurtosis(psd, axis=1, fisher=True, bias=False)
    spectral_skewness = skew(psd, axis=1, bias=False)

    # 6. Crest factor (peak-to-RMS amplitude ratio)
    rms = np.sqrt(mean_power + eps)
    crest_factor = np.max(amp, axis=1) / rms

    # 7. Instantaneous frequency variance (phase difference between adjacent samples)
    dphase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))
    inst_freq_variance = np.var(dphase, axis=1)

    feats = np.column_stack([
        mean_power,
        envelope_variance,
        spectral_centroid,
        spectral_flatness,
        spectral_kurtosis,
        spectral_skewness,
        crest_factor,
        inst_freq_variance,
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
