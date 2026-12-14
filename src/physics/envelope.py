"""Hilbert envelope demodulation & bearing-dynamics physical feature extraction."""

from __future__ import annotations

from typing import Dict, List

import torch


PHYSICS_FEATURE_NAMES: List[str] = [
    "rms",
    "kurtosis",
    "crest_factor",
    "peak_freq_hz",
    "hf_resonance_energy_ratio",
    "spectral_flatness",
    "env_kurtosis",
    "env_spectral_entropy",
    "sideband_impact_index",
    "env_peak_freq_hz",
]


def _hilbert_envelope(x: torch.Tensor) -> torch.Tensor:
    """Compute exact analytic-signal envelope magnitude along the last dimension."""
    n = x.shape[-1]
    xf = torch.fft.fft(x, dim=-1)
    h = torch.zeros(n, dtype=xf.dtype, device=x.device)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    analytic = torch.fft.ifft(xf * h.unsqueeze(0), dim=-1)
    return analytic.abs()


def extract_physics_features(
    signals: torch.Tensor, sampling_rate: int = 12000
) -> torch.Tensor:
    """
    Extract 10 bearing-dynamics & noise-proxy features from [B, L] vibration windows.

    Features:
        0: rms
        1: kurtosis (time-domain excess kurtosis)
        2: crest_factor
        3: peak_freq_hz
        4: hf_resonance_energy_ratio (energy in 2000-5500 Hz / total energy)
        5: spectral_flatness (Wiener entropy: ~1 for white noise, ->0 for tonal/impulsive)
        6: env_kurtosis (Hilbert resonance-band envelope kurtosis)
        7: env_spectral_entropy (normalized envelope spectrum entropy in 5-500 Hz)
        8: sideband_impact_index (peak / median of envelope spectrum in 20-400 Hz)
        9: env_peak_freq_hz (dominant modulation frequency in 5-500 Hz)
    """
    x = signals.float()
    batch_size, length = x.shape

    # Time-domain dynamics
    mean = x.mean(dim=-1, keepdim=True)
    centered = x - mean
    var = centered.square().mean(dim=-1).clamp_min(1e-12)
    rms = x.square().mean(dim=-1).clamp_min(1e-12).sqrt()
    peak = x.abs().max(dim=-1).values
    kurtosis = centered.pow(4).mean(dim=-1) / var.square() - 3.0
    crest_factor = peak / rms

    # Frequency-domain resonance & noise flatness
    spec = torch.fft.rfft(centered, dim=-1)
    freqs = torch.fft.rfftfreq(length, d=1.0 / sampling_rate, device=x.device)
    power = spec.abs().square() / length
    total_power = power.sum(dim=-1).clamp_min(1e-12)
    peak_freq = freqs[power.argmax(dim=-1)]

    hf_mask = (freqs >= 2000.0) & (freqs <= 5500.0)
    hf_energy_ratio = power[:, hf_mask].sum(dim=-1) / total_power

    # Spectral flatness (geometric mean / arithmetic mean) over positive freqs
    pos_power = power[:, 1:].clamp_min(1e-12)
    geo_mean = pos_power.log().mean(dim=-1).exp()
    arith_mean = pos_power.mean(dim=-1).clamp_min(1e-12)
    spectral_flatness = (geo_mean / arith_mean).clamp(0.0, 1.0)

    # High-frequency resonance bandpass [1500, 5500] Hz -> Hilbert envelope demodulation
    bp_mask = ((freqs >= 1500.0) & (freqs <= 5500.0)).to(spec.dtype)
    bp_signal = torch.fft.irfft(spec * bp_mask.unsqueeze(0), n=length, dim=-1)
    env = _hilbert_envelope(bp_signal)
    env_ac = env - env.mean(dim=-1, keepdim=True)
    env_var = env_ac.square().mean(dim=-1).clamp_min(1e-12)
    env_kurtosis = env_ac.pow(4).mean(dim=-1) / env_var.square() - 3.0

    # Envelope spectrum analysis in fault modulation band [5, 500] Hz
    env_spec = torch.fft.rfft(env_ac, dim=-1).abs().square() / length
    mod_mask = (freqs >= 5.0) & (freqs <= 500.0)
    mod_freqs = freqs[mod_mask]
    mod_power = env_spec[:, mod_mask].clamp_min(1e-12)
    mod_prob = mod_power / mod_power.sum(dim=-1, keepdim=True)
    num_mod_bins = max(mod_power.shape[-1], 2)
    env_spectral_entropy = -(mod_prob * mod_prob.log()).sum(dim=-1) / torch.log(
        torch.tensor(float(num_mod_bins), device=x.device)
    )
    env_peak_freq = mod_freqs[mod_power.argmax(dim=-1)]

    # Sideband impact index in [20, 400] Hz
    sb_mask = (freqs >= 20.0) & (freqs <= 400.0)
    sb_power = env_spec[:, sb_mask].clamp_min(1e-12)
    sb_peak = sb_power.max(dim=-1).values
    sb_median = sb_power.median(dim=-1).values.clamp_min(1e-12)
    sideband_index = (sb_peak / sb_median).clamp_max(200.0)

    return torch.stack(
        [
            rms,
            kurtosis,
            crest_factor,
            peak_freq,
            hf_energy_ratio,
            spectral_flatness,
            env_kurtosis,
            env_spectral_entropy,
            sideband_index,
            env_peak_freq,
        ],
        dim=-1,
    )


def format_physics_prompt(row: List[float], sampling_rate: int = 12000) -> str:
    """Convert a 10-dim physics vector into a structured bearing diagnostic prompt."""
    (
        rms,
        kurt,
        crest,
        peak_f,
        hf_ratio,
        flatness,
        env_kurt,
        env_ent,
        sb_idx,
        env_f,
    ) = row

    noise_regime = (
        "heavy broadband noise"
        if flatness > 0.35 or env_ent > 0.88
        else "moderate noise"
        if flatness > 0.18
        else "clear signal"
    )
    impact_regime = (
        "strong cyclic impacts"
        if env_kurt > 1.5 or sb_idx > 12.0
        else "mild modulation"
        if env_kurt > 0.3 or sb_idx > 6.0
        else "smooth vibration"
    )
    return (
        "<|start_prompt|>"
        f"Bearing Diagnostics ({sampling_rate} Hz): condition={noise_regime}; "
        f"dynamics={impact_regime}. "
        f"Time: RMS={rms:.3f}, kurtosis={kurt:.2f}, crest={crest:.2f}. "
        f"Spectrum: peak_freq={peak_f:.0f}Hz, HF_resonance_ratio={hf_ratio:.2f}, "
        f"spectral_flatness={flatness:.2f}. "
        f"Hilbert Envelope: env_kurtosis={env_kurt:.2f}, env_entropy={env_ent:.2f}, "
        f"sideband_index={sb_idx:.1f}, mod_freq={env_f:.1f}Hz."
        "<|end_prompt|>"
    )


def summarize_physics_dict(row: List[float]) -> Dict[str, float]:
    return {name: float(val) for name, val in zip(PHYSICS_FEATURE_NAMES, row)}
