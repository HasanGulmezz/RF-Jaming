"""End-to-end training, evaluation, and plotting pipeline for RF jamming classification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from dataset import CLASS_NAMES, SNR_LEVELS_DB, generate_synthetic_dataset, make_seed_grouped_split, save_dataset
from features import FEATURE_NAMES, extract_handcrafted_features, l2_normalize_iq
from models import FeatureDeepMLP, RawIQControlMLP, RFJammingCNN1D

SEED = 42
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 35
PATIENCE = 6


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_pytorch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
) -> Tuple[nn.Module, Dict[str, list]]:
    """Train a PyTorch classifier with Adam + early stopping on validation loss."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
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
        val_correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += float(loss.item()) * len(by)
                val_correct += int((logits.argmax(dim=1) == by).sum().item())

        val_loss = val_loss_sum / len(y_val)
        val_acc = val_correct / len(y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_pytorch(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, len(x), batch_size):
        bx = torch.from_numpy(x[start:start + batch_size]).to(device)
        preds.append(model(bx).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, snrs: np.ndarray) -> Dict:
    """Compute overall metrics, per-class recall, and per-SNR Macro-F1 / Accuracy."""
    overall_acc = float(accuracy_score(y_true, y_pred))
    overall_f1 = float(f1_score(y_true, y_pred, average="macro"))
    per_class_recall = recall_score(y_true, y_pred, average=None, labels=list(range(len(CLASS_NAMES))))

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

    return {
        "overall_accuracy": overall_acc,
        "overall_macro_f1": overall_f1,
        "per_class_recall": {CLASS_NAMES[i]: float(per_class_recall[i]) for i in range(len(CLASS_NAMES))},
        "per_snr": per_snr,
        "confusion_overall": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
        "confusion_snr_-10": confusion_matrix(
            y_true[snrs == -10], y_pred[snrs == -10], labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "confusion_snr_0": confusion_matrix(
            y_true[snrs == 0], y_pred[snrs == 0], labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "confusion_snr_+18": confusion_matrix(
            y_true[snrs == 18], y_pred[snrs == 18], labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
    }


def save_plots(results: Dict[str, Dict], histories: Dict[str, Dict], out_dir: Path) -> None:
    """Generate SNR robustness curve, training loss curves, and key confusion matrices."""
    sns.set_theme(style="whitegrid")

    # 1. SNR vs Macro-F1 curve
    plt.figure(figsize=(10, 6))
    for model_name, res in results.items():
        df_snr = pd.DataFrame(res["per_snr"])
        plt.plot(df_snr["snr_db"], df_snr["macro_f1"], marker="o", linewidth=2, label=f"{model_name} (Avg F1={res['overall_macro_f1']:.3f})")
    plt.title("Test Macro-F1 Score Across SNR Regimes (-10 dB to +18 dB)", fontsize=13)
    plt.xlabel("Signal-to-Noise Ratio (SNR [dB])", fontsize=11)
    plt.ylabel("Macro-F1 Score", fontsize=11)
    plt.xticks(SNR_LEVELS_DB)
    plt.ylim(0.15, 1.03)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "snr_vs_macro_f1.png", dpi=180)
    plt.close()

    # 2. Training & Validation Loss Curves for the 3 ANNs
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (name, hist) in zip(axes, histories.items()):
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train Loss", linewidth=2)
        ax.plot(epochs, hist["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "ann_training_curves.png", dpi=180)
    plt.close()

    # 3. Confusion matrices for Best CNN at -10 dB, 0 dB, +18 dB
    cnn_res = results["1D-CNN (Raw I/Q)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (title, key) in zip(
        axes,
        [("SNR = -10 dB", "confusion_snr_-10"), ("SNR = 0 dB", "confusion_snr_0"), ("SNR = +18 dB", "confusion_snr_+18")],
    ):
        cm = np.array(cnn_res[key])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)
        ax.set_title(f"1D-CNN @ {title}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / "cnn_confusion_by_snr.png", dpi=180)
    plt.close()


def main() -> None:
    set_seed(SEED)
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    print("[1/5] Generating dataset & enforcing waveform-seed grouped 70/15/15 split...")
    data = generate_synthetic_dataset(seed=SEED)
    save_dataset(data, data_dir)

    iq_raw = data["iq_raw"]
    labels = data["labels"]
    snrs = data["snrs"]
    group_ids = data["group_ids"]

    train_idx, val_idx, test_idx = make_seed_grouped_split(labels, group_ids, seed=SEED)
    print(f"Split sizes -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Verify zero group overlap across splits
    g_tr, g_va, g_te = set(group_ids[train_idx]), set(group_ids[val_idx]), set(group_ids[test_idx])
    assert g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te)

    print("[2/5] Applying L2 normalization and extracting 8 handcrafted features...")
    iq_norm = l2_normalize_iq(iq_raw)
    feats_raw = extract_handcrafted_features(iq_raw)

    # Fit StandardScaler strictly on training data only
    scaler = StandardScaler()
    x_feat_train = scaler.fit_transform(feats_raw[train_idx]).astype(np.float32)
    x_feat_val = scaler.transform(feats_raw[val_idx]).astype(np.float32)
    x_feat_test = scaler.transform(feats_raw[test_idx]).astype(np.float32)

    x_iq_train, x_iq_val, x_iq_test = iq_norm[train_idx], iq_norm[val_idx], iq_norm[test_idx]
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
    snr_test = snrs[test_idx]

    results = {}
    histories = {}
    timings = {}

    print("[3/5] Training ANN Config 1 (1D-CNN on Raw I/Q)...")
    t0 = time.perf_counter()
    cnn = RFJammingCNN1D()
    cnn, hist_cnn = train_pytorch_model(cnn, x_iq_train, y_train, x_iq_val, y_val, device)
    timings["1D-CNN (Raw I/Q)"] = time.perf_counter() - t0
    histories["1D-CNN (Raw I/Q)"] = hist_cnn
    results["1D-CNN (Raw I/Q)"] = evaluate_predictions(y_test, predict_pytorch(cnn, x_iq_test, device), snr_test)

    print("[3/5] Training ANN Config 2 (Control MLP on Raw I/Q)...")
    t0 = time.perf_counter()
    ctrl_mlp = RawIQControlMLP()
    ctrl_mlp, hist_ctrl = train_pytorch_model(ctrl_mlp, x_iq_train, y_train, x_iq_val, y_val, device)
    timings["Control MLP (Raw I/Q)"] = time.perf_counter() - t0
    histories["Control MLP (Raw I/Q)"] = hist_ctrl
    results["Control MLP (Raw I/Q)"] = evaluate_predictions(y_test, predict_pytorch(ctrl_mlp, x_iq_test, device), snr_test)

    print("[3/5] Training ANN Config 3 (Deep MLP on Handcrafted Features)...")
    t0 = time.perf_counter()
    feat_mlp = FeatureDeepMLP(input_dim=len(FEATURE_NAMES))
    feat_mlp, hist_feat = train_pytorch_model(feat_mlp, x_feat_train, y_train, x_feat_val, y_val, device)
    timings["Deep MLP (Features)"] = time.perf_counter() - t0
    histories["Deep MLP (Features)"] = hist_feat
    results["Deep MLP (Features)"] = evaluate_predictions(y_test, predict_pytorch(feat_mlp, x_feat_test, device), snr_test)

    print("[4/5] Training Conventional ML Baselines (Random Forest & RBF-SVM)...")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(x_feat_train, y_train)
    timings["Random Forest (200 trees)"] = time.perf_counter() - t0
    results["Random Forest (200 trees)"] = evaluate_predictions(y_test, rf.predict(x_feat_test), snr_test)

    t0 = time.perf_counter()
    svm = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED)
    svm.fit(x_feat_train, y_train)
    timings["SVM (RBF Kernel)"] = time.perf_counter() - t0
    results["SVM (RBF Kernel)"] = evaluate_predictions(y_test, svm.predict(x_feat_test), snr_test)

    print("[5/5] Saving metrics, summary tables, and plots...")
    summary_rows = []
    for name, res in results.items():
        row = {
            "Model": name,
            "Overall_Accuracy": round(res["overall_accuracy"], 4),
            "Overall_Macro_F1": round(res["overall_macro_f1"], 4),
            "F1_SNR_-10dB": round(res["per_snr"][0]["macro_f1"], 4),
            "F1_SNR_0dB": round([r for r in res["per_snr"] if r["snr_db"] == 0][0]["macro_f1"], 4),
            "F1_SNR_+18dB": round(res["per_snr"][-1]["macro_f1"], 4),
            "Train_Time_Sec": round(timings[name], 2),
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "model_comparison_summary.csv", index=False)
    print("\n=== PRELIMINARY TEST RESULTS SUMMARY ===")
    print(df_summary.to_string(index=False))

    (out_dir / "evaluation_results.json").write_text(json.dumps({"results": results, "timings_sec": timings}, indent=2))
    save_plots(results, histories, out_dir)
    print(f"\nAll outputs saved under: {out_dir}")


if __name__ == "__main__":
    main()
