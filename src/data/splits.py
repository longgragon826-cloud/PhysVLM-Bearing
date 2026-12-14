"""Leak-free block-disjoint data splitting with guard bands for bearing time series."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowRecord:
    """Metadata proving exact raw-index provenance of every extracted window."""

    class_id: int
    file_name: str
    block_id: int
    split: str
    raw_start: int
    raw_end: int


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Inject Additive White Gaussian Noise at an exact signal-to-noise ratio (dB)."""
    sig_power = float(np.mean(signal.astype(np.float64) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(max(noise_power, 1e-12)), size=signal.shape)
    return (signal + noise).astype(np.float32)


def build_block_disjoint_splits(
    csv_root: Path,
    class_file_map: Dict[str, int],
    window_size: int = 1024,
    overlap: int = 512,
    num_blocks_per_class: int = 20,
    guard_band: int = 1024,
    train_blocks: int = 14,
    val_blocks: int = 3,
    test_blocks: int = 3,
    seed: int = 2025,
) -> Tuple[
    Dict[str, Tuple[np.ndarray, np.ndarray]],
    List[WindowRecord],
    Dict[str, object],
]:
    """
    Partition continuous vibration series into disjoint temporal blocks first,
    trim `guard_band` samples at block edges, and slide windows strictly inside
    each isolated block.

    Guarantees ZERO raw sample overlap across train, val, and test splits.
    """
    if train_blocks + val_blocks + test_blocks != num_blocks_per_class:
        raise ValueError("Block counts must sum to num_blocks_per_class.")
    step = window_size - overlap
    if step <= 0:
        raise ValueError("window_size must exceed overlap.")

    rng = np.random.default_rng(seed)
    split_signals: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_labels: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    records: List[WindowRecord] = []

    for file_name, class_id in sorted(class_file_map.items(), key=lambda kv: kv[1]):
        csv_path = csv_root / file_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing dataset CSV: {csv_path}")
        raw_signal = pd.read_csv(csv_path, usecols=[0]).iloc[:, 0].to_numpy(dtype=np.float32)
        total_len = len(raw_signal)
        block_len = total_len // num_blocks_per_class

        perm = rng.permutation(num_blocks_per_class)
        block_split_map = {}
        for idx, blk_id in enumerate(perm):
            if idx < train_blocks:
                block_split_map[int(blk_id)] = "train"
            elif idx < train_blocks + val_blocks:
                block_split_map[int(blk_id)] = "val"
            else:
                block_split_map[int(blk_id)] = "test"

        # Trim guard_band from both ends of every block so adjacent blocks of different
        # splits are separated by at least 2 * guard_band >= 2048 raw samples.
        for blk_id in range(num_blocks_per_class):
            blk_start = blk_id * block_len
            blk_end = (blk_id + 1) * block_len if blk_id < num_blocks_per_class - 1 else total_len
            safe_start = blk_start + guard_band
            safe_end = blk_end - guard_band
            if safe_end - safe_start < window_size:
                continue

            split_name = block_split_map[blk_id]
            starts = range(safe_start, safe_end - window_size + 1, step)
            windows = np.stack([raw_signal[s : s + window_size] for s in starts], axis=0)
            labels = np.full(len(windows), class_id, dtype=np.int64)
            split_signals[split_name].append(windows)
            split_labels[split_name].append(labels)

            for s in starts:
                records.append(
                    WindowRecord(
                        class_id=class_id,
                        file_name=file_name,
                        block_id=blk_id,
                        split=split_name,
                        raw_start=s,
                        raw_end=s + window_size,
                    )
                )

    verify_no_leakage(records, guard_band)

    outputs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    summary: Dict[str, object] = {}
    for split_name in ("train", "val", "test"):
        sigs = np.concatenate(split_signals[split_name], axis=0).astype(np.float32)
        labs = np.concatenate(split_labels[split_name], axis=0).astype(np.int64)
        outputs[split_name] = (sigs, labs)
        unique, counts = np.unique(labs, return_counts=True)
        summary[split_name] = {
            "total": int(len(labs)),
            "per_class": {int(k): int(v) for k, v in zip(unique, counts)},
        }

    return outputs, records, summary


def verify_no_leakage(records: Sequence[WindowRecord], min_guard: int) -> None:
    """Assert zero raw-sample overlap and >= min_guard separation across splits."""
    by_file: Dict[str, List[WindowRecord]] = {}
    for rec in records:
        by_file.setdefault(rec.file_name, []).append(rec)

    for file_name, file_recs in by_file.items():
        ordered = sorted(file_recs, key=lambda r: r.raw_start)
        for a, b in zip(ordered, ordered[1:]):
            if a.split != b.split:
                gap = b.raw_start - a.raw_end
                if gap < min_guard:
                    raise AssertionError(
                        f"Leakage detected in {file_name}: {a.split} [{a.raw_start},{a.raw_end}) "
                        f"vs {b.split} [{b.raw_start},{b.raw_end}), gap={gap} < {min_guard}"
                    )
