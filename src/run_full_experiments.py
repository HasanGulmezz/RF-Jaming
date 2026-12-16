"""Complete validation-tuned, multi-seed experimental suite for COM4573.

Includes:
  1. Validation-only hyperparameter selection (1D-CNN regularization, RF depth, SVM C/gamma).
  2. Multi-seed evaluation (seeds 42, 123, 777) under waveform-seed grouped 70/15/15 splits.
  3. Per-SNR Macro-F1, per-class recall across all 15 SNR steps, and multi-regime confusion matrices.
  4. Parameter counts, inference latency benchmarks, and Random Forest feature importances.
  5. Data-leakage ablation: Waveform-Seed Grouped Split vs. Naive Random Frame Split.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from dataset import CLASS_NAMES, SNR_LEVELS_DB, generate_synthetic_dataset, make_seed_grouped_split, save_dataset
from features import FEATURE_NAMES, extract_handcrafted_features, l2_normalize_iq
from models import FeatureDeepMLP, RawIQControlMLP, RFJammingCNN1D

SEEDS = [42, 123, 777]
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 40
PATIENCE = 7


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_pytorch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    weight_decay: float = 0.0,
    use_scheduler: bool = True,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, list], float]:
    """Train PyTorch model with Adam, optional ReduceLROnPlateau, and early stopping."""
    set_seed(seed)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        if use_scheduler
        else None
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=256,
        shuffle=False,
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for _ in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(by)
        train_loss = train_loss_sum / len(y_train)

        model.eval()
        val_loss_sum = 0.0
        val_preds = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += float(loss.item()) * len(by)
                val_preds.append(logits.argmax(dim=1).cpu().numpy())

        val_loss = val_loss_sum / len(y_val)
        y_vp = np.concatenate(val_preds)
        val_acc = float(accuracy_score(y_val, y_vp))
        val_f1 = float(f1_score(y_val, y_vp, average="macro"))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, elapsed


@torch.no_grad()
def predict_pytorch_timed(model: nn.Module, x: np.ndarray, device: torch.device) -> Tuple[np.ndarray, float]:
    model.eval()
    t0 = time.perf_counter()
    preds = []
    for start in range(0, len(x), 256):
        bx = torch.from_numpy(x[start:start + 256]).to(device)
        preds.append(model(bx).argmax(dim=1).cpu().numpy())
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed_ms_per_1k = (time.perf_counter() - t0) * 1000.0 * (1000.0 / len(x))
    return np.concatenate(preds), elapsed_ms_per_1k


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, snrs: np.ndarray) -> Dict:
    overall_acc = float(accuracy_score(y_true, y_pred))
    overall_f1 = float(f1_score(y_true, y_pred, average="macro"))
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=list(range(len(CLASS_NAMES))))

    per_snr = []
    for snr_db in SNR_LEVELS_DB:
        mask = snrs == snr_db
        yt, yp = y_true[mask], y_pred[mask]
        cls_rec = recall_score(yt, yp, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)
        row = {
            "snr_db": int(snr_db),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        }
        for i, cname in enumerate(CLASS_NAMES):
            row[f"recall_{cname}"] = float(cls_rec[i])
        per_snr.append(row)

    cms = {
        "overall": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
        "snr_-10": confusion_matrix(y_true[snrs == -10], y_pred[snrs == -10], labels=list(range(len(CLASS_NAMES)))).tolist(),
        "snr_-4": confusion_matrix(y_true[snrs == -4], y_pred[snrs == -4], labels=list(range(len(CLASS_NAMES)))).tolist(),
        "snr_0": confusion_matrix(y_true[snrs == 0], y_pred[snrs == 0], labels=list(range(len(CLASS_NAMES)))).tolist(),
        "snr_+18": confusion_matrix(y_true[snrs == 18], y_pred[snrs == 18], labels=list(range(len(CLASS_NAMES)))).tolist(),
    }

    return {
        "overall_accuracy": overall_acc,
        "overall_macro_f1": overall_f1,
        "per_class_recall": {CLASS_NAMES[i]: float(per_class_rec[i]) for i in range(len(CLASS_NAMES))},
        "per_snr": per_snr,
        "confusion_matrices": cms,
    }


def tune_on_validation(
    x_iq_train: np.ndarray,
    x_iq_val: np.ndarray,
    x_feat_train: np.ndarray,
    x_feat_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
) -> Dict:
    """Select regularization and baseline hyperparameters strictly on the validation set."""
    print("[Tuning] Searching validation hyperparameters...")

    # 1. 1D-CNN weight decay
    best_cnn_wd = 0.0
    best_cnn_val_f1 = -1.0
    cnn_trials = []
    for wd in [0.0, 1e-4, 5e-4]:
        m, _, _ = train_pytorch_model(
            RFJammingCNN1D(), x_iq_train, y_train, x_iq_val, y_val,
            device=device, weight_decay=wd, use_scheduler=True, max_epochs=25, patience=5, seed=42,
        )
        vp, _ = predict_pytorch_timed(m, x_iq_val, device)
        vf1 = float(f1_score(y_val, vp, average="macro"))
        cnn_trials.append({"weight_decay": wd, "val_macro_f1": vf1})
        if vf1 > best_cnn_val_f1:
            best_cnn_val_f1 = vf1
            best_cnn_wd = wd

    # 2. Random Forest depth / min_samples_leaf
    best_rf_cfg = {"max_depth": None, "min_samples_leaf": 1}
    best_rf_val_f1 = -1.0
    rf_trials = []
    for md in [None, 16, 24]:
        for msl in [1, 2]:
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=md, min_samples_leaf=msl, random_state=42, n_jobs=-1
            )
            rf.fit(x_feat_train, y_train)
            vf1 = float(f1_score(y_val, rf.predict(x_feat_val), average="macro"))
            rf_trials.append({"max_depth": md, "min_samples_leaf": msl, "val_macro_f1": vf1})
            if vf1 > best_rf_val_f1:
                best_rf_val_f1 = vf1
                best_rf_cfg = {"max_depth": md, "min_samples_leaf": msl}

    # 3. SVM C and gamma
    best_svm_cfg = {"C": 10.0, "gamma": "scale"}
    best_svm_val_f1 = -1.0
    svm_trials = []
    for c_val in [1.0, 5.0, 10.0, 25.0]:
        for g_val in ["scale", 0.1, 0.25]:
            svm = SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=42)
            svm.fit(x_feat_train, y_train)
            vf1 = float(f1_score(y_val, svm.predict(x_feat_val), average="macro"))
            svm_trials.append({"C": c_val, "gamma": g_val, "val_macro_f1": vf1})
            if vf1 > best_svm_val_f1:
                best_svm_val_f1 = vf1
                best_svm_cfg = {"C": c_val, "gamma": g_val}

    print(f"  Best CNN weight_decay={best_cnn_wd} (val F1={best_cnn_val_f1:.4f})")
    print(f"  Best RF cfg={best_rf_cfg} (val F1={best_rf_val_f1:.4f})")
    print(f"  Best SVM cfg={best_svm_cfg} (val F1={best_svm_val_f1:.4f})")

    return {
        "cnn_weight_decay": best_cnn_wd,
        "rf_cfg": best_rf_cfg,
        "svm_cfg": best_svm_cfg,
        "trials": {"cnn": cnn_trials, "rf": rf_trials, "svm": svm_trials},
    }


def run_leakage_ablation(
    iq_norm: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    group_ids: np.ndarray,
    cnn_wd: float,
    device: torch.device,
) -> Dict:
    """Quantify optimistic bias when splitting randomly by frame vs. by waveform seed."""
    print("[Leakage Ablation] Comparing Seed-Grouped Split vs. Naive Random Frame Split...")
    strata = np.array([f"{y}_{s}" for y, s in zip(labels, snrs)])
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(sss1.split(iq_norm, strata))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(sss2.split(iq_norm[temp_idx], strata[temp_idx]))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    # Measure actual group overlap in the naive random split
    tr_g, te_g = set(group_ids[train_idx]), set(group_ids[test_idx])
    overlap_pct = 100.0 * len(tr_g.intersection(te_g)) / len(te_g)

    cnn, _, _ = train_pytorch_model(
        RFJammingCNN1D(), iq_norm[train_idx], labels[train_idx], iq_norm[val_idx], labels[val_idx],
        device=device, weight_decay=cnn_wd, use_scheduler=True, seed=42,
    )
    cnn_preds, _ = predict_pytorch_timed(cnn, iq_norm[test_idx], device)
    cnn_eval = evaluate_predictions(labels[test_idx], cnn_preds, snrs[test_idx])

    ctrl, _, _ = train_pytorch_model(
        RawIQControlMLP(), iq_norm[train_idx], labels[train_idx], iq_norm[val_idx], labels[val_idx],
        device=device, weight_decay=0.0, use_scheduler=True, seed=42,
    )
    ctrl_preds, _ = predict_pytorch_timed(ctrl, iq_norm[test_idx], device)
    ctrl_eval = evaluate_predictions(labels[test_idx], ctrl_preds, snrs[test_idx])

    return {
        "test_group_overlap_pct": overlap_pct,
        "random_split_cnn_macro_f1": cnn_eval["overall_macro_f1"],
        "random_split_cnn_acc": cnn_eval["overall_accuracy"],
        "random_split_ctrl_mlp_macro_f1": ctrl_eval["overall_macro_f1"],
        "random_split_ctrl_mlp_acc": ctrl_eval["overall_accuracy"],
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    npz_path = data_dir / "rf_jamming_dataset.npz"
    if npz_path.exists():
        print(f"Loading cached dataset from {npz_path}...")
        loaded = np.load(npz_path)
        iq_raw = loaded["iq_raw"]
        labels = loaded["labels"]
        snrs = loaded["snrs"]
        group_ids = loaded["group_ids"]
    else:
        print("Generating synthetic dataset...")
        data = generate_synthetic_dataset(seed=42)
        save_dataset(data, data_dir)
        iq_raw, labels, snrs, group_ids = data["iq_raw"], data["labels"], data["snrs"], data["group_ids"]

    iq_norm = l2_normalize_iq(iq_raw)
    feats_raw = extract_handcrafted_features(iq_raw)

    # Validation tuning on Seed 42 split
    tr0, va0, _ = make_seed_grouped_split(labels, group_ids, seed=SEEDS[0])
    sc0 = StandardScaler()
    xf_tr0 = sc0.fit_transform(feats_raw[tr0]).astype(np.float32)
    xf_va0 = sc0.transform(feats_raw[va0]).astype(np.float32)

    tuned = tune_on_validation(
        iq_norm[tr0], iq_norm[va0], xf_tr0, xf_va0, labels[tr0], labels[va0], device=device
    )

    model_names = [
        "1D-CNN (Raw I/Q)",
        "Control MLP (Raw I/Q)",
        "Deep MLP (Features)",
        "Random Forest (200 trees)",
        "SVM (RBF Kernel)",
    ]
    all_runs: Dict[str, List[Dict]] = {m: [] for m in model_names}
    all_timings: Dict[str, List[float]] = {m: [] for m in model_names}
    all_latencies: Dict[str, List[float]] = {m: [] for m in model_names}
    rf_importances = []
    seed42_histories = {}
    param_counts = {
        "1D-CNN (Raw I/Q)": count_parameters(RFJammingCNN1D()),
        "Control MLP (Raw I/Q)": count_parameters(RawIQControlMLP()),
        "Deep MLP (Features)": count_parameters(FeatureDeepMLP(input_dim=len(FEATURE_NAMES))),
        "Random Forest (200 trees)": None,
        "SVM (RBF Kernel)": None,
    }

    for seed in SEEDS:
        print(f"\n=== Running Seed {seed} ===")
        tr_idx, va_idx, te_idx = make_seed_grouped_split(labels, group_ids, seed=seed)

        scaler = StandardScaler()
        xf_tr = scaler.fit_transform(feats_raw[tr_idx]).astype(np.float32)
        xf_va = scaler.transform(feats_raw[va_idx]).astype(np.float32)
        xf_te = scaler.transform(feats_raw[te_idx]).astype(np.float32)

        xi_tr, xi_va, xi_te = iq_norm[tr_idx], iq_norm[va_idx], iq_norm[te_idx]
        y_tr, y_va, y_te = labels[tr_idx], labels[va_idx], labels[te_idx]
        snr_te = snrs[te_idx]

        # 1. 1D-CNN
        cnn, h_cnn, t_cnn = train_pytorch_model(
            RFJammingCNN1D(), xi_tr, y_tr, xi_va, y_va,
            device=device, weight_decay=tuned["cnn_weight_decay"], use_scheduler=True, seed=seed,
        )
        p_cnn, lat_cnn = predict_pytorch_timed(cnn, xi_te, device)
        all_runs["1D-CNN (Raw I/Q)"].append(evaluate_predictions(y_te, p_cnn, snr_te))
        all_timings["1D-CNN (Raw I/Q)"].append(t_cnn)
        all_latencies["1D-CNN (Raw I/Q)"].append(lat_cnn)
        if seed == 42:
            seed42_histories["1D-CNN (Raw I/Q)"] = h_cnn

        # 2. Control MLP
        ctrl, h_ctrl, t_ctrl = train_pytorch_model(
            RawIQControlMLP(), xi_tr, y_tr, xi_va, y_va,
            device=device, weight_decay=0.0, use_scheduler=True, seed=seed,
        )
        p_ctrl, lat_ctrl = predict_pytorch_timed(ctrl, xi_te, device)
        all_runs["Control MLP (Raw I/Q)"].append(evaluate_predictions(y_te, p_ctrl, snr_te))
        all_timings["Control MLP (Raw I/Q)"].append(t_ctrl)
        all_latencies["Control MLP (Raw I/Q)"].append(lat_ctrl)
        if seed == 42:
            seed42_histories["Control MLP (Raw I/Q)"] = h_ctrl

        # 3. Feature Deep MLP
        fmlp, h_fmlp, t_fmlp = train_pytorch_model(
            FeatureDeepMLP(input_dim=len(FEATURE_NAMES)), xf_tr, y_tr, xf_va, y_va,
            device=device, weight_decay=1e-4, use_scheduler=True, seed=seed,
        )
        p_fmlp, lat_fmlp = predict_pytorch_timed(fmlp, xf_te, device)
        all_runs["Deep MLP (Features)"].append(evaluate_predictions(y_te, p_fmlp, snr_te))
        all_timings["Deep MLP (Features)"].append(t_fmlp)
        all_latencies["Deep MLP (Features)"].append(lat_fmlp)
        if seed == 42:
            seed42_histories["Deep MLP (Features)"] = h_fmlp

        # 4. Random Forest
        t0 = time.perf_counter()
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=tuned["rf_cfg"]["max_depth"],
            min_samples_leaf=tuned["rf_cfg"]["min_samples_leaf"],
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(xf_tr, y_tr)
        t_rf = time.perf_counter() - t0
        t_inf0 = time.perf_counter()
        p_rf = rf.predict(xf_te)
        lat_rf = (time.perf_counter() - t_inf0) * 1000.0 * (1000.0 / len(xf_te))
        all_runs["Random Forest (200 trees)"].append(evaluate_predictions(y_te, p_rf, snr_te))
        all_timings["Random Forest (200 trees)"].append(t_rf)
        all_latencies["Random Forest (200 trees)"].append(lat_rf)
        rf_importances.append(rf.feature_importances_.tolist())

        # 5. RBF SVM
        t0 = time.perf_counter()
        svm = SVC(
            kernel="rbf",
            C=tuned["svm_cfg"]["C"],
            gamma=tuned["svm_cfg"]["gamma"],
            random_state=seed,
        )
        svm.fit(xf_tr, y_tr)
        t_svm = time.perf_counter() - t0
        t_inf0 = time.perf_counter()
        p_svm = svm.predict(xf_te)
        lat_svm = (time.perf_counter() - t_inf0) * 1000.0 * (1000.0 / len(xf_te))
        all_runs["SVM (RBF Kernel)"].append(evaluate_predictions(y_te, p_svm, snr_te))
        all_timings["SVM (RBF Kernel)"].append(t_svm)
        all_latencies["SVM (RBF Kernel)"].append(lat_svm)

    # Leakage ablation on seed 42
    leakage = run_leakage_ablation(
        iq_norm, labels, snrs, group_ids, cnn_wd=tuned["cnn_weight_decay"], device=device
    )

    # Aggregate mean ± std summary
    summary_rows = []
    for name in model_names:
        runs = all_runs[name]
        accs = [r["overall_accuracy"] for r in runs]
        f1s = [r["overall_macro_f1"] for r in runs]
        f1_m10 = [r["per_snr"][0]["macro_f1"] for r in runs]
        f1_0 = [[x for x in r["per_snr"] if x["snr_db"] == 0][0]["macro_f1"] for r in runs]
        f1_p18 = [r["per_snr"][-1]["macro_f1"] for r in runs]
        summary_rows.append({
            "Model": name,
            "Params": param_counts[name] if param_counts[name] is not None else "N/A",
            "Acc_Mean": round(float(np.mean(accs)), 4),
            "Acc_Std": round(float(np.std(accs, ddof=1)), 4),
            "MacroF1_Mean": round(float(np.mean(f1s)), 4),
            "MacroF1_Std": round(float(np.std(f1s, ddof=1)), 4),
            "F1_-10dB_Mean": round(float(np.mean(f1_m10)), 4),
            "F1_0dB_Mean": round(float(np.mean(f1_0)), 4),
            "F1_+18dB_Mean": round(float(np.mean(f1_p18)), 4),
            "Train_Sec_Mean": round(float(np.mean(all_timings[name])), 2),
            "Infer_ms_per_1k": round(float(np.mean(all_latencies[name])), 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "multiseed_summary.csv", index=False)
    print("\n=== MULTI-SEED SUMMARY (3 SEEDS: 42, 123, 777) ===")
    print(df_summary.to_string(index=False))

    print("\n=== LEAKAGE ABLATION (SEED 42) ===")
    print(json.dumps(leakage, indent=2))

    # Save full structured payload
    payload = {
        "seeds": SEEDS,
        "tuning": tuned,
        "param_counts": param_counts,
        "runs": all_runs,
        "timings": all_timings,
        "latencies_ms_per_1k": all_latencies,
        "rf_feature_importances": {
            "feature_names": FEATURE_NAMES,
            "mean": np.mean(rf_importances, axis=0).tolist(),
            "std": np.std(rf_importances, axis=0, ddof=1).tolist(),
        },
        "seed42_histories": seed42_histories,
        "leakage_ablation": leakage,
    }
    (out_dir / "full_experiment_results.json").write_text(json.dumps(payload, indent=2))
    print(f"\nFull experiment results saved to {out_dir / 'full_experiment_results.json'}")


if __name__ == "__main__":
    main()
