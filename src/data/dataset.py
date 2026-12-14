"""Datasets for PhysVLM-Bearing supporting clean + noisy cached VLM features and few-shot subsets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class BearingCachedDataset(Dataset):
    """
    Loads cached vibration windows + native Qwen3-VL ViT embeddings.
    Optionally mixes in a pre-cached random-SNR noisy copy during training so
    the noise-adaptive gate experiences varying SNR regimes without test leakage.
    """

    def __init__(
        self,
        clean_pt: Path,
        noisy_pt: Optional[Path] = None,
        noise_prob: float = 0.0,
        indices: Optional[np.ndarray] = None,
        signal_mean: float = 0.0,
        signal_std: float = 1.0,
        seed: int = 2025,
    ) -> None:
        clean = torch.load(clean_pt, map_location="cpu", weights_only=True)
        self.signals_clean = clean["signals"].float()
        self.vis_clean = clean["vis_tokens"]  # [N, 16, 2048] float16
        self.labels = clean["labels"].long()

        self.noisy_available = noisy_pt is not None and noise_prob > 0.0
        if self.noisy_available:
            noisy = torch.load(noisy_pt, map_location="cpu", weights_only=True)
            self.signals_noisy = noisy["signals"].float()
            self.vis_noisy = noisy["vis_tokens"]
        else:
            self.signals_noisy = None
            self.vis_noisy = None

        if indices is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            self.signals_clean = self.signals_clean.index_select(0, idx_t)
            self.vis_clean = self.vis_clean.index_select(0, idx_t)
            self.labels = self.labels.index_select(0, idx_t)
            if self.noisy_available:
                self.signals_noisy = self.signals_noisy.index_select(0, idx_t)
                self.vis_noisy = self.vis_noisy.index_select(0, idx_t)

        self.noise_prob = float(noise_prob)
        self.signal_mean = float(signal_mean)
        self.signal_std = max(float(signal_std), 1e-6)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        use_noisy = self.noisy_available and (self.rng.random() < self.noise_prob)
        if use_noisy:
            raw_sig = self.signals_noisy[idx]
            vis = self.vis_noisy[idx]
        else:
            raw_sig = self.signals_clean[idx]
            vis = self.vis_clean[idx]

        norm_sig = (raw_sig - self.signal_mean) / self.signal_std
        return norm_sig, raw_sig, vis, self.labels[idx]


def sample_few_shot_indices(
    labels: torch.Tensor, shots_per_class: int, num_classes: int = 4, seed: int = 2025
) -> np.ndarray:
    """Select exact balanced k-shot training indices per class."""
    rng = np.random.default_rng(seed)
    labels_np = labels.cpu().numpy()
    chosen = []
    for c in range(num_classes):
        cls_indices = np.where(labels_np == c)[0]
        if len(cls_indices) < shots_per_class:
            raise ValueError(f"Class {c} has {len(cls_indices)} < {shots_per_class} samples.")
        pick = rng.choice(cls_indices, size=shots_per_class, replace=False)
        chosen.append(pick)
    combined = np.concatenate(chosen)
    rng.shuffle(combined)
    return combined
