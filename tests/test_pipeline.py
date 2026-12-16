"""Sanity tests verifying zero data leakage, tensor shapes, and preprocessing integrity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dataset import CLASS_NAMES, SNR_LEVELS_DB, generate_synthetic_dataset, make_seed_grouped_split
from features import FEATURE_NAMES, extract_handcrafted_features, l2_normalize_iq


def test_dataset_and_leakage_free_split() -> None:
    data = generate_synthetic_dataset(waveforms_per_class=20, seed=7)
    n_expected = len(CLASS_NAMES) * 20 * len(SNR_LEVELS_DB)
    assert data["iq_raw"].shape == (n_expected, 2, 128)
    assert data["labels"].shape == (n_expected,)
    assert data["snrs"].shape == (n_expected,)
    assert data["group_ids"].shape == (n_expected,)

    tr, va, te = make_seed_grouped_split(data["labels"], data["group_ids"], seed=7)
    assert len(tr) + len(va) + len(te) == n_expected

    g_tr = set(data["group_ids"][tr].tolist())
    g_va = set(data["group_ids"][va].tolist())
    g_te = set(data["group_ids"][te].tolist())
    assert g_tr.isdisjoint(g_va)
    assert g_tr.isdisjoint(g_te)
    assert g_va.isdisjoint(g_te)

    # Check class & SNR balance in each split
    for idx in (tr, va, te):
        _, cls_counts = np.unique(data["labels"][idx], return_counts=True)
        assert np.all(cls_counts == cls_counts[0])
        _, snr_counts = np.unique(data["snrs"][idx], return_counts=True)
        assert np.all(snr_counts == snr_counts[0])


def test_l2_norm_and_features() -> None:
    data = generate_synthetic_dataset(waveforms_per_class=4, seed=11)
    normed = l2_normalize_iq(data["iq_raw"])
    norms = np.linalg.norm(normed.reshape(len(normed), -1), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    feats = extract_handcrafted_features(data["iq_raw"])
    assert feats.shape == (len(data["iq_raw"]), len(FEATURE_NAMES))
    assert np.all(np.isfinite(feats))
    # Ensure no constant dead features
    assert np.all(np.std(feats, axis=0) > 1e-6)


if __name__ == "__main__":
    test_dataset_and_leakage_free_split()
    test_l2_norm_and_features()
    print("All pipeline sanity tests PASSED.")
