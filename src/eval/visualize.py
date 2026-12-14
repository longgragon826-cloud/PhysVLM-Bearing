"""Generate publication-quality figures for PhysVLM-Bearing experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE


plt.rcParams["axes.unicode_minus"] = False


def setup_style() -> None:
    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")


def plot_snr_robustness(summary: dict, out_path: Path) -> None:
    setup_style()
    abl = summary["ablations"]
    snrs = ["clean", "5dB", "0dB", "-5dB"]
    snr_labels = ["Clean", "5 dB", "0 dB", "-5 dB"]
    series = [
        ("1d_only", "1D Dilated-CNN Only", "#6c757d", "--", "o"),
        ("cwt_vlm_only", "Native VLM-CWT Only", "#2a9d8f", "-.", "s"),
        ("concat", "Dual-Stream Concat", "#e9c46a", ":", "^"),
        ("gated_align", "PhysVLM-Bearing (Gated + Align)", "#d62828", "-", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    for key, label, color, ls, marker in series:
        if key not in abl:
            continue
        accs = [abl[key]["test_snr"][s]["accuracy"] * 100.0 for s in snrs]
        f1s = [abl[key]["test_snr"][s]["macro_f1"] * 100.0 for s in snrs]
        lw = 2.6 if key == "gated_align" else 1.8
        axes[0].plot(snr_labels, accs, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw)
        axes[1].plot(snr_labels, f1s, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw)

    axes[0].set(title="Leak-Free Test Accuracy vs. SNR", xlabel="Test SNR", ylabel="Accuracy (%)")
    axes[1].set(title="Leak-Free Test Macro-F1 vs. SNR", xlabel="Test SNR", ylabel="Macro-F1 (%)")
    for ax in axes:
        ax.set_ylim(20, 102)
        ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("PhysVLM-Bearing: Ablation & Noise Robustness (Block-Disjoint + 1024-pt Guard Band)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_gate_adaptation(viz_features_path: Path, out_path: Path) -> None:
    setup_style()
    payload = torch.load(viz_features_path, map_location="cpu", weights_only=False)
    snrs = ["clean", "5dB", "0dB", "-5dB"]
    labels = ["Clean", "5 dB", "0 dB", "-5 dB"]

    g_means, g_stds = [], []
    vlm_means = []
    distributions = []
    for s in snrs:
        g = payload[s]["gates"].astype(np.float64)
        distributions.append(g)
        g_means.append(g.mean())
        g_stds.append(g.std())
        vlm_means.append(1.0 - g.mean())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    x = np.arange(len(labels))
    width = 0.52
    axes[0].bar(x, g_means, width, label="1D Waveform Weight (g)", color="#264653", alpha=0.9)
    axes[0].bar(
        x,
        vlm_means,
        width,
        bottom=g_means,
        label="VLM-CWT Visual Weight (1 - g)",
        color="#e76f51",
        alpha=0.9,
    )
    for idx, (gm, vm) in enumerate(zip(g_means, vlm_means)):
        axes[0].text(idx, gm / 2, f"{gm:.2f}", ha="center", va="center", color="white", fontweight="bold")
        axes[0].text(idx, gm + vm / 2, f"{vm:.2f}", ha="center", va="center", color="white", fontweight="bold")
    axes[0].set_xticks(x, labels)
    axes[0].set(title="Adaptive Modality Allocation Across Noise Regimes", xlabel="Test SNR", ylabel="Mean Gate Weight")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="upper right", fontsize=8.5)

    vp = axes[1].violinplot(distributions, showmeans=True, showmedians=True)
    for body in vp["bodies"]:
        body.set_facecolor("#457b9d")
        body.set_alpha(0.65)
    axes[1].set_xticks(np.arange(1, len(labels) + 1), labels)
    axes[1].set(title="Sample-wise Gate Distribution g(x)", xlabel="Test SNR", ylabel="Gate g (1D Share)")
    axes[1].set_ylim(0, 1.02)

    fig.suptitle("Noise-Adaptive Gated Cross-Modal Fusion Interpretability", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fewshot(summary: dict, out_path: Path) -> None:
    setup_style()
    fs = summary["fewshot"]
    shots = [5, 20, 50]
    shot_labels = ["5-shot", "20-shot", "50-shot"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    for ax, snr_key, title in zip(axes, ["clean", "0dB"], ["Clean Test Accuracy", "0 dB Noisy Test Accuracy"]):
        y_1d = [fs[f"1d_only_{k}shot"]["test_snr"][snr_key]["accuracy"] * 100.0 for k in shots]
        y_phys = [fs[f"gated_align_{k}shot"]["test_snr"][snr_key]["accuracy"] * 100.0 for k in shots]
        ax.plot(shot_labels, y_1d, "--o", label="1D Dilated-CNN Only", color="#6c757d", linewidth=2.0)
        ax.plot(shot_labels, y_phys, "-D", label="PhysVLM-Bearing", color="#d62828", linewidth=2.5)
        for idx, (a, b) in enumerate(zip(y_1d, y_phys)):
            ax.annotate(f"{a:.1f}%", (idx, a), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
            ax.annotate(f"{b:.1f}%", (idx, b), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
        ax.set(title=title, xlabel="Labeled Samples per Class", ylabel="Accuracy (%)")
        ax.set_ylim(20, 104)
        ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Few-Shot Generalization Under Leak-Free Evaluation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tsne(viz_features_path: Path, out_path: Path) -> None:
    setup_style()
    payload = torch.load(viz_features_path, map_location="cpu", weights_only=False)
    class_names = ["Normal", "Ball Fault", "Inner Race", "Outer Race"]
    colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#d62828"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    rng = np.random.default_rng(2025)
    for ax, snr_key, title in zip(axes, ["clean", "0dB"], ["t-SNE Latent Space (Clean)", "t-SNE Latent Space (0 dB Noise)"]):
        feats = payload[snr_key]["features"]
        labs = payload[snr_key]["labels"]
        max_pts = min(1200, len(feats))
        idx = rng.choice(len(feats), size=max_pts, replace=False)
        emb = TSNE(n_components=2, random_state=2025, perplexity=30, init="pca").fit_transform(feats[idx])
        sub_labs = labs[idx]
        for cid, cname in enumerate(class_names):
            mask = sub_labs == cid
            ax.scatter(emb[mask, 0], emb[mask, 1], s=14, alpha=0.7, color=colors[cid], label=cname)
        ax.set(title=title, xlabel="t-SNE Dim 1", ylabel="t-SNE Dim 2")
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("PhysVLM-Bearing Feature Space Separation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("results/experiment_summary.json"))
    parser.add_argument(
        "--viz_features", type=Path, default=Path("results/physvlm_gated_align/viz_features.pt")
    )
    parser.add_argument("--assets_dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))

    if summary.get("ablations"):
        plot_snr_robustness(summary, args.assets_dir / "fig1_snr_robustness.png")
    if args.viz_features.exists():
        plot_gate_adaptation(args.viz_features, args.assets_dir / "fig2_gate_adaptation.png")
        plot_tsne(args.viz_features, args.assets_dir / "fig4_tsne_space.png")
    if summary.get("fewshot"):
        plot_fewshot(summary, args.assets_dir / "fig3_fewshot_curve.png")
    print(f"[viz] Saved figures to {args.assets_dir}")


if __name__ == "__main__":
    main()
