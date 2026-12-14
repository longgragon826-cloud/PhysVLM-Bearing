"""Training, temperature calibration, ablation, SNR robustness, and few-shot runner."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.dataset import BearingCachedDataset, sample_few_shot_indices
from src.models.physvlm import PhysVLMBearingModel
from src.physics.envelope import extract_physics_features


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_train_stats(
    clean_pt: Path,
    noisy_pt: Optional[Path],
    noise_prob: float,
    indices: Optional[np.ndarray],
    sampling_rate: int,
) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
    clean = torch.load(clean_pt, map_location="cpu", weights_only=True)
    sigs = clean["signals"].float()
    if indices is not None:
        sigs = sigs.index_select(0, torch.as_tensor(indices, dtype=torch.long))
    if noisy_pt is not None and noise_prob > 0.0:
        noisy = torch.load(noisy_pt, map_location="cpu", weights_only=True)
        n_sigs = noisy["signals"].float()
        if indices is not None:
            n_sigs = n_sigs.index_select(0, torch.as_tensor(indices, dtype=torch.long))
        all_sigs = torch.cat([sigs, n_sigs], dim=0)
    else:
        all_sigs = sigs

    sig_mean = float(sigs.mean().item())
    sig_std = float(sigs.std(unbiased=False).clamp_min(1e-6).item())

    phys_list = []
    for start in range(0, len(all_sigs), 512):
        phys_list.append(extract_physics_features(all_sigs[start : start + 512], sampling_rate))
    phys_all = torch.cat(phys_list, dim=0)
    phys_mean = phys_all.mean(dim=0)
    phys_std = phys_all.std(dim=0, unbiased=False).clamp_min(1e-6)
    return sig_mean, sig_std, phys_mean, phys_std


def build_optimizer(model: PhysVLMBearingModel, lr_task: float, lr_lora: float, weight_decay: float):
    task_decay, task_no_decay, lora_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        elif p.ndim == 1 or name.endswith(".bias"):
            task_no_decay.append(p)
        else:
            task_decay.append(p)

    groups = []
    max_lrs = []
    if task_decay:
        groups.append({"params": task_decay, "lr": lr_task, "weight_decay": weight_decay})
        max_lrs.append(lr_task)
    if task_no_decay:
        groups.append({"params": task_no_decay, "lr": lr_task, "weight_decay": 0.0})
        max_lrs.append(lr_task)
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 0.0})
        max_lrs.append(lr_lora)
    return AdamW(groups, betas=(0.9, 0.999)), max_lrs


@torch.no_grad()
def evaluate_loader(
    model: PhysVLMBearingModel,
    loader: DataLoader,
    device: torch.device,
    temperature_scale: float = 1.0,
    collect_features: bool = False,
) -> Dict[str, object]:
    model.eval()
    logits_all, labels_all, gates_all, feats_all = [], [], [], []
    for norm_sig, raw_sig, vis, y in loader:
        norm_sig = norm_sig.to(device, dtype=torch.bfloat16, non_blocking=True)
        raw_sig = raw_sig.to(device, non_blocking=True)
        vis = vis.to(device, dtype=torch.bfloat16, non_blocking=True)
        out = model(norm_sig, raw_sig, vis, return_details=collect_features)
        logits_all.append(out["logits"].float().cpu())
        labels_all.append(y.cpu())
        gates_all.append(out["gate_weight"].float().cpu())
        if collect_features:
            feats_all.append(out["pooled_feature"].float().cpu())

    logits = torch.cat(logits_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    gates = torch.cat(gates_all, dim=0)

    scaled_logits = logits / max(temperature_scale, 1e-3)
    probs = F.softmax(scaled_logits, dim=-1)
    confs, preds = probs.max(dim=-1)
    acc = float((preds == labels).float().mean().item())
    f1 = float(f1_score(labels.numpy(), preds.numpy(), average="macro", zero_division=0))
    loss = float(F.cross_entropy(logits, labels).item())

    res: Dict[str, object] = {
        "loss": loss,
        "accuracy": acc,
        "macro_f1": f1,
        "gate_mean": float(gates.mean().item()),
        "gate_std": float(gates.std(unbiased=False).item()),
        "confidence_mean": float(confs.mean().item()),
        "low_conf_frac": float((confs < 0.70).float().mean().item()),
    }
    if collect_features:
        res["features"] = torch.cat(feats_all, dim=0).numpy()
        res["labels"] = labels.numpy()
        res["gates"] = gates.numpy()
        res["logits"] = logits
    return res


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit scalar temperature T > 0 on validation logits to calibrate confidence."""
    log_t = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp().clamp(0.1, 10.0), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.1, 10.0).item())


def run_experiment(
    exp_name: str,
    cfg: Dict[str, object],
    cache_dir: Path,
    out_dir: Path,
    fusion_mode: str,
    epochs: int,
    lambda_align: float,
    shots_per_class: Optional[int] = None,
    noise_prob_override: Optional[float] = None,
    save_checkpoint: bool = False,
) -> Dict[str, object]:
    seed = int(cfg["project"]["seed"])
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    tr_cfg = cfg["training"]

    clean_pt = cache_dir / "train_clean.pt"
    noisy_pt = cache_dir / "train_noisy.pt"
    noise_prob = (
        float(tr_cfg["train_noise_prob"])
        if noise_prob_override is None
        else float(noise_prob_override)
    )

    indices = None
    if shots_per_class is not None:
        raw_clean = torch.load(clean_pt, map_location="cpu", weights_only=True)
        indices = sample_few_shot_indices(
            raw_clean["labels"], shots_per_class, int(cfg["project"]["num_classes"]), seed
        )

    sig_mean, sig_std, phys_mean, phys_std = compute_train_stats(
        clean_pt, noisy_pt, noise_prob, indices, int(data_cfg["sampling_rate"])
    )

    train_ds = BearingCachedDataset(
        clean_pt,
        noisy_pt=noisy_pt,
        noise_prob=noise_prob,
        indices=indices,
        signal_mean=sig_mean,
        signal_std=sig_std,
        seed=seed,
    )
    val_ds = BearingCachedDataset(
        cache_dir / "val_clean.pt", signal_mean=sig_mean, signal_std=sig_std
    )

    bs = min(int(tr_cfg["batch_size"]), max(len(train_ds), 1))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=False, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, pin_memory=True)

    model = PhysVLMBearingModel(
        vlm_model_root=str(model_cfg["vlm_model_root"]),
        num_classes=int(cfg["project"]["num_classes"]),
        llm_layers=int(model_cfg["llm_layers"]),
        llm_dim=int(model_cfg["llm_dim"]),
        branch_dim=int(model_cfg["branch_dim"]),
        num_temporal_tokens=int(model_cfg["num_temporal_tokens"]),
        sampling_rate=int(data_cfg["sampling_rate"]),
        lora_rank=int(model_cfg["lora_rank"]),
        lora_alpha=int(model_cfg["lora_alpha"]),
        lora_dropout=float(model_cfg["lora_dropout"]),
        temperature=float(model_cfg["temperature"]),
        dropout=float(model_cfg["dropout"]),
        fusion_mode=fusion_mode,
        phys_mean=phys_mean,
        phys_std=phys_std,
    ).to(device=device, dtype=torch.bfloat16)

    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad} | {
        "phys_mean",
        "phys_std",
    }
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer, max_lrs = build_optimizer(
        model,
        float(tr_cfg["lr_task"]),
        float(tr_cfg["lr_lora"]),
        float(tr_cfg["weight_decay"]),
    )
    steps_per_epoch = max(len(train_loader), 1)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(tr_cfg["label_smoothing"]))

    best_val_acc = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, align_sum, n_seen = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"[{exp_name}] Ep {epoch:02d}/{epochs:02d}", leave=False)
        for norm_sig, raw_sig, vis, y in pbar:
            norm_sig = norm_sig.to(device, dtype=torch.bfloat16, non_blocking=True)
            raw_sig = raw_sig.to(device, non_blocking=True)
            vis = vis.to(device, dtype=torch.bfloat16, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out = model(norm_sig, raw_sig, vis)
            ce_loss = criterion(out["logits"].float(), y)
            al_loss = out["align_loss"].float()
            loss = ce_loss + (lambda_align * al_loss if fusion_mode == "gated_align" else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip"]))
            optimizer.step()
            scheduler.step()

            bs_cur = y.shape[0]
            loss_sum += float(ce_loss.item()) * bs_cur
            align_sum += float(al_loss.item()) * bs_cur
            n_seen += bs_cur

        val_res = evaluate_loader(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_ce": loss_sum / max(n_seen, 1),
            "train_align": align_sum / max(n_seen, 1),
            "val_loss": val_res["loss"],
            "val_acc": val_res["accuracy"],
            "val_f1": val_res["macro_f1"],
            "val_gate_mean": val_res["gate_mean"],
        }
        history.append(row)
        print(
            f"[{exp_name}] Ep {epoch:02d}/{epochs:02d} | CE {row['train_ce']:.4f} | "
            f"Align {row['train_align']:.4f} | Val Acc {row['val_acc']:.4%} | "
            f"Val F1 {row['val_f1']:.4f} | Gate g={row['val_gate_mean']:.3f}"
        )

        if row["val_acc"] > best_val_acc:
            best_val_acc = row["val_acc"]
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
                if k in trainable_keys
            }

    assert best_state is not None
    model.load_state_dict(best_state, strict=False)

    # Calibrate temperature on validation set
    val_det = evaluate_loader(model, val_loader, device, collect_features=True)
    temp = fit_temperature(val_det["logits"], torch.from_numpy(val_det["labels"]))

    if save_checkpoint:
        ckpt_dir = out_dir / exp_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "trainable_state": best_state,
                "sig_mean": sig_mean,
                "sig_std": sig_std,
                "phys_mean": phys_mean,
                "phys_std": phys_std,
                "temperature": temp,
                "fusion_mode": fusion_mode,
                "best_epoch": best_epoch,
            },
            ckpt_dir / "best_model.pt",
        )

    # Evaluate across Clean / 5 dB / 0 dB / -5 dB
    snr_tags = [
        ("clean", cache_dir / "test_clean.pt"),
        ("5dB", cache_dir / "test_snr_5db.pt"),
        ("0dB", cache_dir / "test_snr_0db.pt"),
        ("-5dB", cache_dir / "test_snr_neg5db.pt"),
    ]
    snr_results = {}
    viz_payload = {}
    for snr_label, pt_path in snr_tags:
        test_ds = BearingCachedDataset(pt_path, signal_mean=sig_mean, signal_std=sig_std)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, pin_memory=True)
        collect = save_checkpoint
        res = evaluate_loader(model, test_loader, device, temperature_scale=temp, collect_features=collect)
        if collect:
            viz_payload[snr_label] = {
                "features": res.pop("features"),
                "labels": res.pop("labels"),
                "gates": res.pop("gates"),
            }
            res.pop("logits", None)
        snr_results[snr_label] = res
        print(
            f"  -> [{exp_name}] Test {snr_label:>4s}: Acc={res['accuracy']:.4%}, "
            f"F1={res['macro_f1']:.4f}, Gate g={res['gate_mean']:.3f}±{res['gate_std']:.3f}, "
            f"Conf={res['confidence_mean']:.3f}"
        )

    if save_checkpoint and viz_payload:
        torch.save(viz_payload, out_dir / exp_name / "viz_features.pt")

    elapsed_s = time.time() - t_start
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "exp_name": exp_name,
        "fusion_mode": fusion_mode,
        "shots_per_class": shots_per_class,
        "train_samples": len(train_ds),
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "temperature": temp,
        "elapsed_sec": elapsed_s,
        "history": history,
        "test_snr": snr_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("all", "ablation", "fewshot", "full_only"),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    proj_root = args.config.resolve().parent.parent
    cache_dir = proj_root / "cache"
    out_dir = proj_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = args.epochs or int(cfg["training"]["epochs"])
    lam = float(cfg["model"]["lambda_align"])
    summary_path = out_dir / "experiment_summary.json"
    if summary_path.exists():
        results: Dict[str, object] = json.loads(summary_path.read_text(encoding="utf-8"))
        results.setdefault("ablations", {})
        results.setdefault("fewshot", {})
    else:
        results = {"ablations": {}, "fewshot": {}}

    def persist() -> None:
        summary_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.suite in ("all", "full_only") and "gated_align" not in results["ablations"]:
        res_full = run_experiment(
            "physvlm_gated_align",
            cfg,
            cache_dir,
            out_dir,
            fusion_mode="gated_align",
            epochs=epochs,
            lambda_align=lam,
            save_checkpoint=True,
        )
        results["ablations"]["gated_align"] = res_full
        persist()

    if args.suite in ("all", "ablation"):
        target_modes = args.modes or ("1d_only", "cwt_vlm_only", "concat")
        for mode in target_modes:
            if mode in results["ablations"]:
                continue
            res = run_experiment(
                f"ablation_{mode}",
                cfg,
                cache_dir,
                out_dir,
                fusion_mode=mode,
                epochs=epochs,
                lambda_align=0.0,
                save_checkpoint=False,
            )
            results["ablations"][mode] = res
            persist()

    if args.suite in ("all", "fewshot"):
        fs_epochs = max(epochs * 3, 16)
        for shots in (5, 20, 50):
            for mode in ("1d_only", "gated_align"):
                key = f"{mode}_{shots}shot"
                if key in results["fewshot"]:
                    continue
                res = run_experiment(
                    f"fewshot_{key}",
                    cfg,
                    cache_dir,
                    out_dir,
                    fusion_mode=mode,
                    epochs=fs_epochs,
                    lambda_align=lam if mode == "gated_align" else 0.0,
                    shots_per_class=shots,
                    save_checkpoint=False,
                )
                results["fewshot"][key] = res
                persist()

    persist()
    print(f"[done] All experiment metrics saved to {summary_path}")


if __name__ == "__main__":
    main()
