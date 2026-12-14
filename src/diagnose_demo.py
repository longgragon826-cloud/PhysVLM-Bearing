"""Dual-Channel Bearing Diagnostic Demo: Calibrated Discrimination + VLM Physical Attribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from src.models.physvlm import PhysVLMBearingModel
from src.physics.envelope import extract_physics_features, summarize_physics_dict


CLASS_LABELS_ZH = [
    "正常状态 (Normal)",
    "滚动体故障 (Ball Fault)",
    "内圈故障 (Inner Race Fault)",
    "外圈故障 (Outer Race Fault)",
]


@torch.no_grad()
def run_channel_1_classifier(
    cfg: Dict[str, object],
    ckpt_path: Path,
    raw_sig: torch.Tensor,
    vis_tokens: torch.Tensor,
    device: torch.device,
) -> Dict[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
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
        fusion_mode=str(ckpt["fusion_mode"]),
        phys_mean=ckpt["phys_mean"],
        phys_std=ckpt["phys_std"],
    ).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(ckpt["trainable_state"], strict=False)
    model.eval()

    norm_sig = ((raw_sig - float(ckpt["sig_mean"])) / max(float(ckpt["sig_std"]), 1e-6)).unsqueeze(0)
    out = model(
        norm_sig.to(device, dtype=torch.bfloat16),
        raw_sig.unsqueeze(0).to(device),
        vis_tokens.unsqueeze(0).to(device, dtype=torch.bfloat16),
    )

    temp = float(ckpt["temperature"])
    probs = F.softmax(out["logits"].float() / max(temp, 1e-3), dim=-1)[0].cpu()
    conf, pred_id = probs.max(dim=-1)
    gate_1d = float(out["gate_weight"][0].float().item())
    phys_dict = summarize_physics_dict(out["phys_raw"][0].cpu().tolist())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "pred_id": int(pred_id.item()),
        "pred_label": CLASS_LABELS_ZH[int(pred_id.item())],
        "calibrated_confidence": float(conf.item()),
        "uncertainty_warning": bool(float(conf.item()) < 0.70),
        "class_probs": {CLASS_LABELS_ZH[i]: float(probs[i].item()) for i in range(len(CLASS_LABELS_ZH))},
        "gate_1d_weight": gate_1d,
        "gate_vlm_cwt_weight": 1.0 - gate_1d,
        "physics": phys_dict,
    }


@torch.no_grad()
def run_channel_2_vlm_report(
    vlm_model_root: str,
    cwt_image_path: Path,
    ch1: Dict[str, object],
    snr_desc: str,
    device: torch.device,
) -> str:
    processor = AutoProcessor.from_pretrained(vlm_model_root, local_files_only=True)
    vlm = AutoModelForImageTextToText.from_pretrained(
        vlm_model_root, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()

    phys = ch1["physics"]
    warn_text = "【注意：当前置信度低于0.70，存在不确定性，建议人工复核或延长采样】" if ch1["uncertainty_warning"] else "【高置信度判别】"
    prompt_text = (
        "你是一名工业旋转机械故障诊断专家。请结合输入的 CWT 时频图与以下物理监测结果，生成简洁、专业的中文《轴承智能诊断与运维建议报告》（包含：1.故障结论与可信度 2.物理机理与模态归因 3.分级运维建议，控制在220字以内）。\n"
        f"- 工况说明：{snr_desc}\n"
        f"- 判别通道输出：{ch1['pred_label']}，校准置信度={ch1['calibrated_confidence']:.2%} {warn_text}\n"
        f"- 噪声自适应门控权重：1D波形分支权重 g={ch1['gate_1d_weight']:.2%}，CWT时频视觉分支权重 (1-g)={ch1['gate_vlm_cwt_weight']:.2%}\n"
        f"- Hilbert包络物理指标：包络峭度={phys['env_kurtosis']:.2f}，包络谱熵={phys['env_spectral_entropy']:.2f}，"
        f"高频共振带能量占比={phys['hf_resonance_energy_ratio']:.2%}，边带冲击指数={phys['sideband_impact_index']:.1f}，"
        f"主调制频率={phys['env_peak_freq_hz']:.1f}Hz，频谱平坦度={phys['spectral_flatness']:.2f}。"
    )

    image = Image.open(cwt_image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_input], images=[image], padding=True, return_tensors="pt").to(device)
    generated_ids = vlm.generate(**inputs, max_new_tokens=320, do_sample=False)
    trimmed = generated_ids[0][inputs.input_ids.shape[1] :]
    report = processor.decode(trimmed, skip_special_tokens=True).strip()

    del vlm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="PhysVLM-Bearing Dual-Channel Diagnosis Demo")
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("results/physvlm_gated_align/best_model.pt"))
    parser.add_argument("--snr", type=str, default=None, choices=("clean", "5dB", "0dB", "-5dB"))
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--sample_cache", type=Path, default=Path("cache/test_snr_0db.pt"))
    parser.add_argument("--sample_pos", type=int, default=3, help="Index within saved demo_indices (0..11)")
    parser.add_argument("--snr_desc", type=str, default=None)
    parser.add_argument("--save_json", type=Path, default=Path("results/demo_diagnosis_sample.json"))
    args = parser.parse_args()

    if args.snr is not None:
        snr_map = {
            "clean": (Path("cache/test_clean.pt"), "Clean 无噪声测试工况"),
            "5dB": (Path("cache/test_snr_5db.pt"), "5 dB 高斯白噪声测试工况"),
            "0dB": (Path("cache/test_snr_0db.pt"), "0 dB 强高斯白噪声测试工况"),
            "-5dB": (Path("cache/test_snr_neg5db.pt"), "-5 dB 极端强噪声测试工况"),
        }
        args.sample_cache, auto_desc = snr_map[args.snr]
        if args.snr_desc is None:
            args.snr_desc = auto_desc
    if args.snr_desc is None:
        args.snr_desc = "0 dB 强高斯白噪声测试工况"
    if args.index is not None:
        args.sample_pos = args.index
    if not args.config.exists():
        args.config = Path("configs/default.yaml")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(args.sample_cache, map_location="cpu", weights_only=True)
    demo_indices = data["demo_indices"]
    pos = min(max(args.sample_pos, 0), len(demo_indices) - 1)
    idx = demo_indices[pos]
    raw_sig = data["signals"][idx]
    true_label = int(data["labels"][idx].item())
    vis_tokens = data["vis_tokens"][idx]
    demo_rgb = data["demo_rgb"][pos].numpy()

    demo_img_path = args.save_json.parent / "demo_cwt_sample.png"
    demo_img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(demo_rgb, mode="RGB").save(demo_img_path)

    ch1 = run_channel_1_classifier(cfg, args.ckpt, raw_sig, vis_tokens, device)
    report = run_channel_2_vlm_report(
        str(cfg["model"]["vlm_model_root"]), demo_img_path, ch1, args.snr_desc, device
    )

    output = {
        "ground_truth": CLASS_LABELS_ZH[true_label],
        "snr_condition": args.snr_desc,
        "cwt_image": str(demo_img_path),
        "channel_1_discrimination": ch1,
        "channel_2_vlm_report": report,
    }
    args.save_json.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 60)
    print(f"真实类别: {output['ground_truth']} | 测试工况: {args.snr_desc}")
    print(f"判别通道: {ch1['pred_label']} (置信度={ch1['calibrated_confidence']:.2%}, 预警={ch1['uncertainty_warning']})")
    print(f"门控权重: 1D={ch1['gate_1d_weight']:.2%} | VLM-CWT={ch1['gate_vlm_cwt_weight']:.2%}")
    print("-" * 60)
    print("解释生成通道 (Qwen3-VL-2B 原生多模态诊断报告):")
    print(report)
    print("=" * 60)


if __name__ == "__main__":
    main()
