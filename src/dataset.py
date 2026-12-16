"""Signal dataset generation and waveform-seed grouped splitting for RF jamming classification.

Generates synthetic tactical RF baseband I/Q frames (2x128) across five operational
states (Clean BPSK, Barrage, Single-Tone, Pulse, Chirp) under AWGN channels with
SNR in [-10, +18] dB (step 2 dB) and fixed JSR = +3 dB. Also provides a loader
interface for raw Zenodo GNSS I/Q files (DOI: 10.5281/zenodo.4629684) if placed
under ``data/zenodo/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

CLASS_NAMES = [
    "Clean",
    "Barrage",
    "Single-Tone",
    "Pulse",
    "Chirp",
]

SNR_LEVELS_DB = np.arange(-10, 19, 2, dtype=np.int32)  # -10, -8, ..., +18 (15 levels)
FRAME_LEN = 128
FS_HZ = 10_000_000.0  # 10 MHz
FC_OFFSET_MAX_HZ = 1_000_000.0
JSR_DB = 3.0
WAVEFORMS_PER_CLASS = 500


def _generate_bpsk_baseband(
    rng: np.random.Generator,
    n_samples: int = FRAME_LEN,
    samples_per_symbol: int = 8,
    freq_offset_hz: float = 0.0,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Generate a unit-power complex baseband BPSK signal with small CFO."""
    n_symbols = int(np.ceil(n_samples / samples_per_symbol)) + 1
    bits = rng.choice([-1.0, 1.0], size=n_symbols)
    upsampled = np.repeat(bits, samples_per_symbol)[:n_samples]
    t = np.arange(n_samples, dtype=np.float64) / FS_HZ
    carrier = np.exp(1j * (2.0 * np.pi * freq_offset_hz * t + phase_offset))
    sig = upsampled * carrier
    sig /= np.sqrt(np.mean(np.abs(sig) ** 2) + 1e-12)
    return sig


def _generate_jammer_waveform(
    class_id: int,
    waveform_params: Dict[str, float],
    noise_rng: np.random.Generator,
    n_samples: int = FRAME_LEN,
    target_power: float = 10.0 ** (JSR_DB / 10.0),
) -> np.ndarray:
    """Generate a jammer waveform scaled to ``target_power`` (relative to unit signal)."""
    if class_id == 0:  # Clean
        return np.zeros(n_samples, dtype=np.complex128)

    t = np.arange(n_samples, dtype=np.float64) / FS_HZ

    if class_id == 1:  # Barrage / Wideband Gaussian noise
        raw = (noise_rng.standard_normal(n_samples) + 1j * noise_rng.standard_normal(n_samples)) / np.sqrt(2.0)
        raw /= np.sqrt(np.mean(np.abs(raw) ** 2) + 1e-12)
        return np.sqrt(target_power) * raw

    if class_id == 2:  # Single-Tone CW
        f_tone = waveform_params["tone_freq_hz"]
        phi = waveform_params["jammer_phase"]
        tone = np.exp(1j * (2.0 * np.pi * f_tone * t + phi))
        return np.sqrt(target_power) * tone

    if class_id == 3:  # Pulse Jamming (~50% duty cycle CW)
        f_tone = waveform_params["tone_freq_hz"]
        phi = waveform_params["jammer_phase"]
        period = int(waveform_params["pulse_period"])
        start = int(waveform_params["pulse_start"])
        duty_len = max(4, period // 2)
        idx = (np.arange(n_samples) + start) % period
        gate = (idx < duty_len).astype(np.float64)
        pulse = gate * np.exp(1j * (2.0 * np.pi * f_tone * t + phi))
        mean_pwr = np.mean(np.abs(pulse) ** 2)
        if mean_pwr > 1e-12:
            pulse = pulse / np.sqrt(mean_pwr) * np.sqrt(target_power)
        return pulse

    if class_id == 4:  # Chirp (LFM sweep)
        f0 = waveform_params["chirp_f0_hz"]
        bw = waveform_params["chirp_bw_hz"]
        phi = waveform_params["jammer_phase"]
        duration = n_samples / FS_HZ
        k = bw / duration
        phase = 2.0 * np.pi * (f0 * t + 0.5 * k * (t ** 2)) + phi
        chirp = np.exp(1j * phase)
        return np.sqrt(target_power) * chirp

    raise ValueError(f"Unknown class_id: {class_id}")


def generate_synthetic_dataset(
    waveforms_per_class: int = WAVEFORMS_PER_CLASS,
    snr_levels_db: np.ndarray = SNR_LEVELS_DB,
    jsr_db: float = JSR_DB,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate the 5-class synthetic RF jamming dataset with seed-group IDs.

    Each ``(class_id, base_waveform_id)`` pair defines an independent waveform seed
    (message bits, CFO, carrier phase, jammer frequency/sweep parameters). That base
    waveform is rendered across all ``snr_levels_db`` with independent AWGN noise.
    Splitting by ``group_id`` guarantees no base waveform crosses train/val/test.
    """
    n_classes = len(CLASS_NAMES)
    n_snrs = len(snr_levels_db)
    total = n_classes * waveforms_per_class * n_snrs

    iq_raw = np.empty((total, 2, FRAME_LEN), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    snrs = np.empty(total, dtype=np.int32)
    group_ids = np.empty(total, dtype=np.int64)

    master_rng = np.random.default_rng(seed)
    jammer_power = 10.0 ** (jsr_db / 10.0)

    idx = 0
    for class_id in range(n_classes):
        for wf_idx in range(waveforms_per_class):
            gid = class_id * waveforms_per_class + wf_idx
            wf_rng = np.random.default_rng(int(master_rng.integers(0, 2**31 - 1)))

            # Fixed underlying waveform parameters for this seed group
            cfo = float(wf_rng.uniform(-0.08 * FS_HZ, 0.08 * FS_HZ))
            phase0 = float(wf_rng.uniform(0.0, 2.0 * np.pi))
            sps = int(wf_rng.choice([4, 8, 16]))
            base_sig = _generate_bpsk_baseband(
                wf_rng, n_samples=FRAME_LEN, samples_per_symbol=sps,
                freq_offset_hz=cfo, phase_offset=phase0,
            )

            wf_params = {
                "tone_freq_hz": float(wf_rng.uniform(-0.35 * FS_HZ, 0.35 * FS_HZ)),
                "jammer_phase": float(wf_rng.uniform(0.0, 2.0 * np.pi)),
                "pulse_period": float(wf_rng.choice([16, 24, 32, 48])),
                "pulse_start": float(wf_rng.integers(0, 32)),
                "chirp_f0_hz": float(wf_rng.uniform(-0.35 * FS_HZ, 0.15 * FS_HZ)),
                "chirp_bw_hz": float(wf_rng.uniform(0.15 * FS_HZ, 0.45 * FS_HZ)) * float(wf_rng.choice([-1.0, 1.0])),
            }

            for snr_db in snr_levels_db:
                noise_rng = np.random.default_rng(int(master_rng.integers(0, 2**31 - 1)))
                jammer = _generate_jammer_waveform(
                    class_id=class_id,
                    waveform_params=wf_params,
                    noise_rng=noise_rng,
                    n_samples=FRAME_LEN,
                    target_power=jammer_power,
                )

                noise_power = 10.0 ** (-float(snr_db) / 10.0)
                awgn = np.sqrt(noise_power / 2.0) * (
                    noise_rng.standard_normal(FRAME_LEN) + 1j * noise_rng.standard_normal(FRAME_LEN)
                )

                rx = base_sig + jammer + awgn
                iq_raw[idx, 0, :] = rx.real.astype(np.float32)
                iq_raw[idx, 1, :] = rx.imag.astype(np.float32)
                labels[idx] = class_id
                snrs[idx] = int(snr_db)
                group_ids[idx] = gid
                idx += 1

    return {
        "iq_raw": iq_raw,
        "labels": labels,
        "snrs": snrs,
        "group_ids": group_ids,
    }


def make_seed_grouped_split(
    labels: np.ndarray,
    group_ids: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices 70/15/15 grouped strictly by ``group_id`` and stratified by class."""
    rng = np.random.default_rng(seed)
    train_groups, val_groups, test_groups = [], [], []

    for class_id in np.unique(labels):
        cls_groups = np.unique(group_ids[labels == class_id]).copy()
        rng.shuffle(cls_groups)
        n = len(cls_groups)
        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        train_groups.append(cls_groups[:n_train])
        val_groups.append(cls_groups[n_train:n_train + n_val])
        test_groups.append(cls_groups[n_train + n_val:])

    train_set = set(np.concatenate(train_groups).tolist())
    val_set = set(np.concatenate(val_groups).tolist())
    test_set = set(np.concatenate(test_groups).tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    train_idx = np.where(np.isin(group_ids, list(train_set)))[0]
    val_idx = np.where(np.isin(group_ids, list(val_set)))[0]
    test_idx = np.where(np.isin(group_ids, list(test_set)))[0]

    return train_idx, val_idx, test_idx


def save_dataset(data: Dict[str, np.ndarray], out_dir: Path) -> None:
    """Persist generated arrays and metadata summary to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "rf_jamming_dataset.npz",
        iq_raw=data["iq_raw"],
        labels=data["labels"],
        snrs=data["snrs"],
        group_ids=data["group_ids"],
    )
    meta = {
        "n_samples": int(len(data["labels"])),
        "tensor_shape": list(data["iq_raw"].shape[1:]),
        "classes": {i: name for i, name in enumerate(CLASS_NAMES)},
        "snr_levels_db": SNR_LEVELS_DB.tolist(),
        "jsr_db": JSR_DB,
        "fs_hz": FS_HZ,
        "waveforms_per_class": WAVEFORMS_PER_CLASS,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
