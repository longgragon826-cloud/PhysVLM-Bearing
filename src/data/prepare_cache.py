"""Build leak-free block-disjoint splits, CWT spectrograms, and Qwen3-VL ViT caches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml

from src.data.cwt_gpu import GPUCWTGenerator
from src.data.splits import add_awgn, build_block_disjoint_splits
from src.models.vlm_vision import Qwen3VLVisionExtractor


def cache_split(
    name: str,
    signals: np.ndarray,
    labels: np.ndarray,
    cwt_gen: GPUCWTGenerator,
    vit: Qwen3VLVisionExtractor,
    cache_dir: Path,
    save_sample_cwt: bool = False,
) -> None:
    t0 = time.time()
    rgb = cwt_gen.windows_to_rgb(signals, batch_size=256)
    vis_tokens = vit.extract_rgb_batch(rgb, batch_size=128)
    out_path = cache_dir / f"{name}.pt"
    payload = {
        "signals": torch.from_numpy(signals.astype(np.float32)),
        "labels": torch.from_numpy(labels.astype(np.int64)),
        "vis_tokens": vis_tokens,  # [N, 16, 2048] float16
    }
    if save_sample_cwt:
        # Save a handful of raw RGB CWT images for the diagnostic demo & visualization
        sample_idx = []
        for cls_id in range(4):
            cls_pos = np.where(labels == cls_id)[0]
            if len(cls_pos) > 0:
                sample_idx.extend(cls_pos[:3].tolist())
        payload["demo_indices"] = sample_idx
        payload["demo_rgb"] = torch.from_numpy(rgb[sample_idx])
    torch.save(payload, out_path)
    print(f"[cache] {name}: {len(signals)} samples saved to {out_path} ({time.time() - t0:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    proj_root = args.config.resolve().parent.parent
    cache_dir = proj_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    cwt_cfg = cfg["cwt"]
    seed = int(cfg["project"]["seed"])

    splits, _, summary = build_block_disjoint_splits(
        csv_root=Path(data_cfg["csv_root"]),
        class_file_map=data_cfg["class_file_map"],
        window_size=int(data_cfg["window_size"]),
        overlap=int(data_cfg["overlap"]),
        num_blocks_per_class=int(data_cfg["num_blocks_per_class"]),
        guard_band=int(data_cfg["guard_band"]),
        train_blocks=int(data_cfg["train_blocks"]),
        val_blocks=int(data_cfg["val_blocks"]),
        test_blocks=int(data_cfg["test_blocks"]),
        seed=seed,
    )
    print("[splits] Leak-free verification PASSED:", json.dumps(summary, ensure_ascii=False))
    (cache_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cwt_gen = GPUCWTGenerator(
        window_size=int(data_cfg["window_size"]),
        sampling_frequency=float(data_cfg["sampling_rate"]),
        min_frequency=float(cwt_cfg["min_frequency"]),
        max_frequency=float(cwt_cfg["max_frequency"]),
        wavelet_name=str(cwt_cfg["wavelet"]),
        num_scales=int(cwt_cfg["num_scales"]),
        image_size=int(cwt_cfg["image_size"]),
    )
    vit = Qwen3VLVisionExtractor(cfg["model"]["vlm_model_root"])

    # 1. Train (clean) + Train (moderate random-SNR [2, 15] dB copy for noise-adaptive gate)
    train_sig, train_lab = splits["train"]
    cache_split("train_clean", train_sig, train_lab, cwt_gen, vit, cache_dir)

    rng = np.random.default_rng(seed + 101)
    train_noisy_sig = np.empty_like(train_sig)
    snrs = rng.uniform(2.0, 15.0, size=len(train_sig))
    for i in range(len(train_sig)):
        train_noisy_sig[i] = add_awgn(train_sig[i], float(snrs[i]), rng)
    cache_split("train_noisy", train_noisy_sig, train_lab, cwt_gen, vit, cache_dir)

    # 2. Validation (clean)
    val_sig, val_lab = splits["val"]
    cache_split("val_clean", val_sig, val_lab, cwt_gen, vit, cache_dir)

    # 3. Test sets across Clean / 5 dB / 0 dB / -5 dB
    test_sig, test_lab = splits["test"]
    cache_split("test_clean", test_sig, test_lab, cwt_gen, vit, cache_dir, save_sample_cwt=True)

    for snr_db in (5.0, 0.0, -5.0):
        tag = f"test_snr_{int(snr_db)}db".replace("-", "neg")
        noisy_test = np.stack(
            [add_awgn(test_sig[i], snr_db, rng) for i in range(len(test_sig))], axis=0
        )
        cache_split(tag, noisy_test, test_lab, cwt_gen, vit, cache_dir, save_sample_cwt=True)


if __name__ == "__main__":
    main()
