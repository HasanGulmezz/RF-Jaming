"""Generate 300 DPI poster-ready plots and detailed per-SNR breakdown tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dataset import CLASS_NAMES, SNR_LEVELS_DB


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    payload = json.loads((out_dir / "full_experiment_results.json").read_text())

    runs = payload["runs"]
    leakage = payload["leakage_ablation"]
    rf_imp = payload["rf_feature_importances"]
    histories = payload["seed42_histories"]
    summary_df = pd.read_csv(out_dir / "multiseed_summary.csv")

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    palette = {
        "1D-CNN (Raw I/Q)": "#1f77b4",
        "Control MLP (Raw I/Q)": "#ff7f0e",
        "Deep MLP (Features)": "#2ca02c",
        "Random Forest (200 trees)": "#d62728",
        "SVM (RBF Kernel)": "#9467bd",
    }

    # 1. Per-SNR Macro-F1 Mean ± Std shaded curve + CSV export
    per_snr_rows = []
    plt.figure(figsize=(10.5, 6.0))
    for model_name, model_runs in runs.items():
        f1_mat = np.array([[row["macro_f1"] for row in r["per_snr"]] for r in model_runs])
        mean_f1 = f1_mat.mean(axis=0)
        std_f1 = f1_mat.std(axis=0, ddof=1)
        color = palette[model_name]

        avg_f1 = float(np.mean([r["overall_macro_f1"] for r in model_runs]))
        plt.plot(SNR_LEVELS_DB, mean_f1, marker="o", linewidth=2.2, color=color,
                 label=f"{model_name} (Mean F1={avg_f1:.3f})")
        plt.fill_between(SNR_LEVELS_DB, np.clip(mean_f1 - std_f1, 0, 1), np.clip(mean_f1 + std_f1, 0, 1),
                         color=color, alpha=0.14)

        for s_idx, snr_db in enumerate(SNR_LEVELS_DB):
            row = {
                "Model": model_name,
                "SNR_dB": int(snr_db),
                "MacroF1_Mean": round(float(mean_f1[s_idx]), 4),
                "MacroF1_Std": round(float(std_f1[s_idx]), 4),
            }
            for cname in CLASS_NAMES:
                rec_vals = [r["per_snr"][s_idx][f"recall_{cname}"] for r in model_runs]
                row[f"Recall_{cname}_Mean"] = round(float(np.mean(rec_vals)), 4)
            per_snr_rows.append(row)

    pd.DataFrame(per_snr_rows).to_csv(out_dir / "per_snr_breakdown.csv", index=False)

    plt.title("SNR Robustness Curve: Test Macro-F1 Across 3 Seeds (Mean ± 1 SD)", fontsize=13.5, fontweight="bold")
    plt.xlabel("Signal-to-Noise Ratio (SNR [dB])")
    plt.ylabel("Macro-F1 Score")
    plt.xticks(SNR_LEVELS_DB)
    plt.ylim(0.15, 1.03)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "poster_snr_vs_macro_f1_multiseed.png", dpi=300)
    plt.close()

    # 2. Per-class Recall vs SNR for 1D-CNN vs Deep MLP (Features)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, mname in zip(axes, ["1D-CNN (Raw I/Q)", "Deep MLP (Features)"]):
        model_runs = runs[mname]
        for cname in CLASS_NAMES:
            rec_mat = np.array([[row[f"recall_{cname}"] for row in r["per_snr"]] for r in model_runs])
            ax.plot(SNR_LEVELS_DB, rec_mat.mean(axis=0), marker="o", linewidth=2.0, label=cname)
        ax.set_title(f"Per-Class Recall vs. SNR: {mname}", fontweight="bold")
        ax.set_xlabel("SNR [dB]")
        ax.set_xticks(SNR_LEVELS_DB[::2])
        ax.set_ylim(-0.02, 1.04)
        ax.legend(loc="lower right", frameon=True)
    axes[0].set_ylabel("Class Recall (Mean over 3 Seeds)")
    plt.tight_layout()
    plt.savefig(out_dir / "poster_per_class_recall_vs_snr.png", dpi=300)
    plt.close()

    # 3. Confusion matrices (Seed 42) for 1D-CNN and Deep MLP at -10 dB, 0 dB, +18 dB
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    regimes = [("SNR = -10 dB", "snr_-10"), ("SNR = 0 dB", "snr_0"), ("SNR = +18 dB", "snr_+18")]
    for row_idx, mname in enumerate(["1D-CNN (Raw I/Q)", "Deep MLP (Features)"]):
        cms = runs[mname][0]["confusion_matrices"]
        for col_idx, (title, key) in enumerate(regimes):
            ax = axes[row_idx, col_idx]
            cm = np.array(cms[key])
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES,
                        yticklabels=CLASS_NAMES, ax=ax, cbar=False)
            ax.set_title(f"{mname}\n@ {title}", fontsize=11, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Predicted")
            if col_idx == 0:
                ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / "poster_confusion_matrices.png", dpi=300)
    plt.close()

    # 4. Leakage Ablation + Random Forest Feature Importances
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Leakage ablation bar chart
    cnn_honest = float(summary_df.loc[summary_df["Model"] == "1D-CNN (Raw I/Q)", "MacroF1_Mean"].iloc[0])
    ctrl_honest = float(summary_df.loc[summary_df["Model"] == "Control MLP (Raw I/Q)", "MacroF1_Mean"].iloc[0])
    x_pos = np.arange(2)
    width = 0.34
    axes[0].bar(x_pos - width / 2, [cnn_honest, ctrl_honest], width, label="Waveform-Seed Grouped (No Leakage)", color="#2ca02c")
    axes[0].bar(
        x_pos + width / 2,
        [leakage["random_split_cnn_macro_f1"], leakage["random_split_ctrl_mlp_macro_f1"]],
        width,
        label="Naive Random Split (100% Seed Overlap)",
        color="#d62728",
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["1D-CNN (Raw I/Q)", "Control MLP (Raw I/Q)"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Test Macro-F1")
    axes[0].set_title("Data Leakage Impact: Grouped vs. Random Split", fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True)
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02),
                         ha="center", fontsize=9.5, fontweight="bold")

    # Right: RF Feature Importances
    fnames = np.array(rf_imp["feature_names"])
    fmeans = np.array(rf_imp["mean"])
    fstds = np.array(rf_imp["std"])
    order = np.argsort(fmeans)
    axes[1].barh(fnames[order], fmeans[order], xerr=fstds[order], color="#1f77b4", capsize=3)
    axes[1].set_xlabel("Gini Importance (Mean ± SD over 3 Seeds)")
    axes[1].set_title("Random Forest Handcrafted Feature Importance", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "poster_leakage_and_features.png", dpi=300)
    plt.close()

    # 5. Tuned ANN Training & Validation Loss Curves (Seed 42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (mname, hist) in zip(axes, histories.items()):
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(ep, hist["train_loss"], label="Train Loss", linewidth=2.0)
        ax.plot(ep, hist["val_loss"], label="Val Loss", linewidth=2.0, linestyle="--")
        ax.set_title(mname, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "poster_ann_training_curves.png", dpi=300)
    plt.close()

    print("Generated all 300 DPI poster figures and per_snr_breakdown.csv.")


if __name__ == "__main__":
    main()
