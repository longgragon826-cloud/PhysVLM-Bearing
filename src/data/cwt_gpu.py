"""GPU-accelerated CWT spectrogram computation returning 128x128 RGB uint8 arrays."""

from __future__ import annotations

import math
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len


class GPUCWTGenerator:
    """Computes exact PyWavelets CWT spectrograms on CUDA and renders 128x128 RGB images."""

    def __init__(
        self,
        window_size: int = 1024,
        sampling_frequency: float = 12000.0,
        min_frequency: float = 1.0,
        max_frequency: float = 512.0,
        wavelet_name: str = "cmor1.0-0.5",
        num_scales: int = 128,
        image_size: int = 128,
        device: torch.device | None = None,
    ) -> None:
        self.window_size = window_size
        self.image_size = image_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        wavelet = pywt.DiscreteContinuousWavelet(wavelet_name)
        central_freq = pywt.central_frequency(wavelet)
        scales = central_freq / (np.array([max_frequency, min_frequency]) / sampling_frequency)
        scales = np.linspace(scales[0], scales[1], num_scales)

        int_psi, x_grid = pywt.integrate_wavelet(wavelet, precision=12)
        int_psi = np.conj(int_psi).astype(np.complex64)
        step = x_grid[1] - x_grid[0]

        groups = {}
        for scale_idx, scale in enumerate(scales):
            j = (np.arange(scale * (x_grid[-1] - x_grid[0]) + 1) / (scale * step)).astype(int)
            if j[-1] >= int_psi.size:
                j = np.extract(j < int_psi.size, j)
            psi_scale = int_psi[j][::-1].copy()
            conv_len = window_size + psi_scale.size - 1
            fft_len = next_fast_len(conv_len)
            groups.setdefault(fft_len, []).append((scale_idx, float(scale), psi_scale, conv_len))

        self.precomputed = []
        for fft_len, items in groups.items():
            chunks = []
            for start in range(0, len(items), 16):
                chunk = items[start : start + 16]
                wav_tensor = torch.stack(
                    [
                        F.pad(torch.from_numpy(item[2]), (0, fft_len - len(item[2])))
                        for item in chunk
                    ]
                ).to(self.device)
                fft_wav = torch.fft.fft(wav_tensor, n=fft_len, dim=-1)
                meta = [(item[0], math.sqrt(item[1]), item[3]) for item in chunk]
                chunks.append((fft_wav, meta))
            self.precomputed.append((fft_len, chunks))

        cmap = plt.get_cmap("jet")
        self.jet_lut = (cmap(np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).round().astype(np.uint8)

    @torch.no_grad()
    def windows_to_rgb(self, windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Convert [N, window_size] signals into [N, image_size, image_size, 3] RGB uint8."""
        total = len(windows)
        rgb_out = np.empty((total, self.image_size, self.image_size, 3), dtype=np.uint8)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_np = windows[start:end].astype(np.float32, copy=False)
            batch_t = torch.from_numpy(batch_np).to(self.device)
            cwt_mag = torch.empty(
                (len(batch_np), 128, self.window_size), dtype=torch.float32, device=self.device
            )

            for fft_len, chunks in self.precomputed:
                fft_data = torch.fft.fft(batch_t, n=fft_len, dim=-1)
                for fft_wav, meta in chunks:
                    conv = torch.fft.ifft(fft_wav.unsqueeze(1) * fft_data.unsqueeze(0), dim=-1)
                    for ci, (scale_idx, sqrt_scale, conv_len) in enumerate(meta):
                        c_slice = conv[ci, :, :conv_len]
                        coef = -sqrt_scale * (c_slice[:, 1:] - c_slice[:, :-1])
                        d = (coef.shape[-1] - self.window_size) / 2.0
                        if d > 0:
                            coef = coef[:, math.floor(d) : -math.ceil(d)]
                        cwt_mag[:, scale_idx, :] = coef.abs()

            resized = F.interpolate(
                cwt_mag.unsqueeze(1),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            mags = resized.cpu().numpy()
            for i in range(len(mags)):
                mag_2d = mags[i]
                lo, hi = float(mag_2d.min()), float(mag_2d.max())
                norm = (mag_2d - lo) / (hi - lo + 1e-12)
                indices = np.clip((np.flipud(norm) * 255.0).round().astype(np.int32), 0, 255)
                rgb_out[start + i] = self.jet_lut[indices]

        return rgb_out
