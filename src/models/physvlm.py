"""PhysVLM-Bearing: Dual-Stream Noise-Adaptive Gated VLM with Physics Alignment."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from src.physics.envelope import extract_physics_features, format_physics_prompt


class MultiScaleDilated1DBranch(nn.Module):
    """
    Captures high-frequency impact pulses (dilation=1), medium transients (dilation=2),
    and low-frequency cyclic modulations (dilation=4), downsampling 1024 -> 8 tokens.
    """

    def __init__(self, branch_dim: int = 512, num_tokens: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        c_stem = 64
        self.stem_d1 = nn.Sequential(
            nn.Conv1d(1, c_stem, kernel_size=5, padding=2, dilation=1),
            nn.GroupNorm(8, c_stem),
            nn.GELU(),
        )
        self.stem_d2 = nn.Sequential(
            nn.Conv1d(1, c_stem, kernel_size=5, padding=4, dilation=2),
            nn.GroupNorm(8, c_stem),
            nn.GELU(),
        )
        self.stem_d4 = nn.Sequential(
            nn.Conv1d(1, c_stem, kernel_size=5, padding=8, dilation=4),
            nn.GroupNorm(8, c_stem),
            nn.GELU(),
        )

        in_ch = c_stem * 3
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 256, kernel_size=5, stride=4, padding=2),   # 1024 -> 256
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(256, 384, kernel_size=5, stride=4, padding=2),     # 256 -> 64
            nn.GroupNorm(16, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(384, branch_dim, kernel_size=3, stride=4, padding=1),  # 64 -> 16
            nn.GroupNorm(16, branch_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(num_tokens),  # 16 -> 8 temporal tokens
        )
        self.norm = nn.LayerNorm(branch_dim)

    def forward(self, norm_sig: torch.Tensor) -> torch.Tensor:
        x = norm_sig.unsqueeze(1)  # [B, 1, 1024]
        ms = torch.cat([self.stem_d1(x), self.stem_d2(x), self.stem_d4(x)], dim=1)
        tokens = self.encoder(ms).transpose(1, 2)  # [B, 8, branch_dim]
        return self.norm(tokens)


class VLMVisionAdapter(nn.Module):
    """
    Adapts frozen Qwen3-VL native ViT time tokens [B, 8, 2048] and frequency-band
    tokens [B, 8, 2048] into time-aligned 2D time-frequency representations [B, 8, branch_dim].
    """

    def __init__(
        self, vlm_dim: int = 2048, branch_dim: int = 512, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.time_proj = nn.Sequential(
            nn.LayerNorm(vlm_dim),
            nn.Linear(vlm_dim, branch_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.freq_proj = nn.Sequential(
            nn.LayerNorm(vlm_dim),
            nn.Linear(vlm_dim, branch_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=branch_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(branch_dim)
        self.ffn = nn.Sequential(
            nn.Linear(branch_dim, branch_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(branch_dim * 2, branch_dim),
        )
        self.norm2 = nn.LayerNorm(branch_dim)

    def forward(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        # vis_tokens: [B, 16, 2048] -> time_raw [B, 8, 2048], freq_raw [B, 8, 2048]
        t_tok = self.time_proj(vis_tokens[:, :8, :])
        f_tok = self.freq_proj(vis_tokens[:, 8:, :])
        attn_out, _ = self.cross_attn(t_tok, f_tok, f_tok, need_weights=False)
        h = self.norm1(t_tok + attn_out)
        h = self.norm2(h + self.ffn(h))
        return h  # [B, 8, branch_dim]


class NoiseAdaptiveGate(nn.Module):
    """
    Computes an interpretable sample-wise modality gate g in (0, 1) driven by
    Hilbert physics/noise indicators and global dual-stream representations:
        z = g * h_1D + (1 - g) * h_VLM_CWT
    """

    def __init__(self, branch_dim: int = 512, phys_dim: int = 10, dropout: float = 0.1) -> None:
        super().__init__()
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.net = nn.Sequential(
            nn.Linear(branch_dim * 2 + phys_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self, h_1d: torch.Tensor, h_vlm: torch.Tensor, phys_z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_1d = h_1d.mean(dim=1)
        g_vlm = h_vlm.mean(dim=1)
        p_feat = self.phys_norm(phys_z)
        gate_logits = self.net(torch.cat([g_1d, g_vlm, p_feat], dim=-1))
        g = torch.sigmoid(gate_logits)  # [B, 1]
        z = g.unsqueeze(-1) * h_1d + (1.0 - g.unsqueeze(-1)) * h_vlm
        return z, g.squeeze(-1)


class ContrastiveAlignmentHead(nn.Module):
    """Symmetric InfoNCE cross-modal alignment between 1D waveform and VLM-CWT tokens."""

    def __init__(self, branch_dim: int = 512, proj_dim: int = 256, temperature: float = 0.07) -> None:
        super().__init__()
        self.proj_1d = nn.Sequential(
            nn.Linear(branch_dim, branch_dim),
            nn.GELU(),
            nn.Linear(branch_dim, proj_dim),
        )
        self.proj_vlm = nn.Sequential(
            nn.Linear(branch_dim, branch_dim),
            nn.GELU(),
            nn.Linear(branch_dim, proj_dim),
        )
        self.temperature = temperature

    def forward(self, h_1d: torch.Tensor, h_vlm: torch.Tensor) -> torch.Tensor:
        u = F.normalize(self.proj_1d(h_1d.mean(dim=1)).float(), dim=-1)
        v = F.normalize(self.proj_vlm(h_vlm.mean(dim=1)).float(), dim=-1)
        logits = (u @ v.T) / self.temperature
        targets = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


class PhysVLMBearingModel(nn.Module):
    """
    PhysVLM-Bearing:
      - Multi-Scale Dilated 1D Vibration Branch
      - Native Qwen3-VL ViT CWT Branch
      - Physics-Driven Noise-Adaptive Gated Fusion
      - Symmetric InfoNCE Contrastive Alignment
      - Qwen3-VL 4-Layer Language Backbone (LoRA) + Physics Semantic Prompt
    """

    def __init__(
        self,
        vlm_model_root: str,
        num_classes: int = 4,
        llm_layers: int = 4,
        llm_dim: int = 2048,
        branch_dim: int = 512,
        num_temporal_tokens: int = 8,
        sampling_rate: int = 12000,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        temperature: float = 0.07,
        dropout: float = 0.1,
        fusion_mode: str = "gated_align",
        phys_mean: Optional[torch.Tensor] = None,
        phys_std: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"1d_only", "cwt_vlm_only", "concat", "gated_align"}:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        self.fusion_mode = fusion_mode
        self.sampling_rate = sampling_rate
        self.llm_dim = llm_dim

        # Register train-set physics standardization buffers for stable gating
        self.register_buffer(
            "phys_mean",
            phys_mean.clone().float() if phys_mean is not None else torch.zeros(10),
        )
        self.register_buffer(
            "phys_std",
            phys_std.clone().float().clamp_min(1e-6)
            if phys_std is not None
            else torch.ones(10),
        )

        # Dual-stream encoders
        self.branch_1d = MultiScaleDilated1DBranch(
            branch_dim=branch_dim, num_tokens=num_temporal_tokens, dropout=dropout
        )
        self.branch_vlm = VLMVisionAdapter(
            vlm_dim=llm_dim, branch_dim=branch_dim, dropout=dropout
        )
        self.gate = NoiseAdaptiveGate(branch_dim=branch_dim, phys_dim=10, dropout=dropout)
        self.concat_proj = nn.Sequential(
            nn.Linear(branch_dim * 2, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )
        self.align_head = ContrastiveAlignmentHead(
            branch_dim=branch_dim, proj_dim=256, temperature=temperature
        )

        # Bridge multimodal fused tokens + physics token into Qwen3-VL embedding space
        self.multimodal_to_llm = nn.Sequential(
            nn.LayerNorm(branch_dim),
            nn.Linear(branch_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.phys_to_llm = nn.Sequential(
            nn.Linear(10, 256),
            nn.GELU(),
            nn.Linear(256, llm_dim),
        )

        # Load Qwen3-VL language backbone (4 layers + LoRA)
        cfg = AutoConfig.from_pretrained(vlm_model_root, local_files_only=True)
        cfg.text_config.num_hidden_layers = llm_layers
        cfg.text_config.output_attentions = False
        cfg.text_config.output_hidden_states = True
        cfg.text_config.use_cache = False
        cfg.output_attentions = False
        cfg.output_hidden_states = True

        full_vlm = AutoModelForImageTextToText.from_pretrained(
            vlm_model_root,
            config=cfg,
            local_files_only=True,
            dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,
        )
        lang_model = full_vlm.model.language_model
        del full_vlm
        for p in lang_model.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.llm = get_peft_model(lang_model, lora_cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(vlm_model_root, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.layer_mix_count = min(4, llm_layers)
        self.layer_mix_logits = nn.Parameter(torch.zeros(self.layer_mix_count))
        self.classifier = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, num_classes),
        )

    def forward(
        self,
        norm_sig: torch.Tensor,
        raw_sig: torch.Tensor,
        vis_tokens: torch.Tensor,
        return_details: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # 1. Hilbert physics & noise-proxy features (on physical raw waveform)
        with torch.no_grad():
            phys_raw = extract_physics_features(raw_sig.float(), self.sampling_rate)
            phys_z = (phys_raw - self.phys_mean) / self.phys_std
            phys_rows = phys_raw.cpu().tolist()

        # 2. Dual-stream encodings
        h_1d = self.branch_1d(norm_sig)
        h_vlm = self.branch_vlm(vis_tokens)

        align_loss = torch.zeros((), device=norm_sig.device, dtype=torch.float32)
        if self.fusion_mode == "1d_only":
            z = h_1d
            gate_w = torch.ones(norm_sig.shape[0], device=norm_sig.device)
        elif self.fusion_mode == "cwt_vlm_only":
            z = h_vlm
            gate_w = torch.zeros(norm_sig.shape[0], device=norm_sig.device)
        elif self.fusion_mode == "concat":
            z = self.concat_proj(torch.cat([h_1d, h_vlm], dim=-1))
            gate_w = torch.full((norm_sig.shape[0],), 0.5, device=norm_sig.device)
        else:
            z, gate_w = self.gate(h_1d, h_vlm, phys_z.to(h_1d.dtype))
            align_loss = self.align_head(h_1d, h_vlm)

        # 3. Structured physical semantic prompt -> LLM token embeddings
        prompts = [format_physics_prompt(r, self.sampling_rate) for r in phys_rows]
        tok = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        prompt_ids = tok.input_ids.to(norm_sig.device)
        prompt_mask = tok.attention_mask.to(norm_sig.device)
        prompt_embeds = self.llm.get_input_embeddings()(prompt_ids)

        # Project fused multimodal tokens + 1 dense physics embedding token
        mm_embeds = self.multimodal_to_llm(z)  # [B, 8, 2048]
        phys_token = self.phys_to_llm(phys_z.to(mm_embeds.dtype)).unsqueeze(1)  # [B, 1, 2048]
        signal_embeds = torch.cat([phys_token, mm_embeds], dim=1)  # [B, 9, 2048]

        llm_inputs = torch.cat([prompt_embeds, signal_embeds], dim=1)
        sig_mask = torch.ones(
            (norm_sig.shape[0], signal_embeds.shape[1]),
            dtype=prompt_mask.dtype,
            device=norm_sig.device,
        )
        attn_mask = torch.cat([prompt_mask, sig_mask], dim=1)

        out = self.llm(
            inputs_embeds=llm_inputs,
            attention_mask=attn_mask,
            output_hidden_states=True,
        )
        selected = torch.stack(out.hidden_states[-self.layer_mix_count :], dim=0)
        weights = torch.softmax(self.layer_mix_logits, dim=0).to(selected.dtype)
        fused_hidden = (selected * weights[:, None, None, None]).sum(dim=0)
        pooled = fused_hidden[:, -signal_embeds.shape[1] :, :].mean(dim=1)
        logits = self.classifier(pooled)

        result = {
            "logits": logits,
            "align_loss": align_loss,
            "gate_weight": gate_w,
            "phys_raw": phys_raw,
        }
        if return_details:
            result["pooled_feature"] = pooled
            result["h_1d_pool"] = h_1d.mean(dim=1)
            result["h_vlm_pool"] = h_vlm.mean(dim=1)
        return result
