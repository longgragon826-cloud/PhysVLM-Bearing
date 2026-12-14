# PhysVLM-Bearing: 基于 Qwen3-VL 的多模态工业故障诊断系统

面向滚动轴承振动信号（CWRU 12 kHz 多工况）的多模态视觉-语言故障诊断框架：采用**时间块隔离加缓冲带的无泄露数据划分**，真正接入 **Qwen3-VL-2B-Instruct 原生视觉编码器**提取 CWT 时频图深层表征，并与多尺度一维卷积振动分支进行**噪声自适应门控融合**，结合 **Hilbert 包络谱物理提示词**、跨模态对比对齐与 LoRA 微调，支持故障判别与中文诊断建议生成。

---

## 核心设计与工程改进

1. **严格无泄露划分（[src/data/splits.py](src/data/splits.py)）**
   - 传统滑窗（`window_size=1024, overlap=512`）后再随机划分会导致相邻窗口共享 50% 原始信号跨集泄露。
   - 本项目先将每类连续信号划分为 20 个时间块（14 训练 / 3 验证 / 3 测试），并在块边界丢弃 **1,024 点缓冲带**，随后在各块内部独立滑窗，确保训练、验证与测试集 **0 点信号重叠**。
2. **原生 VLM 视觉分支 + 多尺度一维振动门控融合（[src/models/physvlm.py](src/models/physvlm.py)、[src/models/vlm_vision.py](src/models/vlm_vision.py)）**
   - 直接启用 `Qwen3-VL-2B-Instruct` 原生 ViT 视觉编码器提取 GPU 加速 CWT 时频图特征（[src/data/cwt_gpu.py](src/data/cwt_gpu.py)），避免浅层卷积压缩丢失 2D 时频结构；
   - 一维分支采用多尺度空洞卷积提取局部冲击与低频周期调制；
   - 引入门控融合网络动态调节时序与视觉两路权重，并联合跨模态对比对齐损失与前 4 层 LoRA 微调语言主干。
3. **物理特征注入与诊断输出（[src/physics/envelope.py](src/physics/envelope.py)、[src/diagnose_demo.py](src/diagnose_demo.py)）**
   - 对每个振动窗做 Hilbert 包络解调，提取包络峭度、包络谱熵、高频共振带能量比等物理统计量，构造结构化文本提示词输入语言模型；
   - 推理端支持输出故障类别、温度缩放校准置信度、两路模态权重及结构化中文排查建议。

---

## 无泄露实测结果（CWRU 12 kHz 四分类）

全部指标保存于 [results/experiment_summary.json](results/experiment_summary.json)。

### 1. 强噪声鲁棒性对比（全量无泄露测试集）

| 模型配置 | Clean 准确率 | 5 dB 准确率 | 0 dB 强噪声准确率 | -5 dB 极端噪声准确率 |
|---|---:|---:|---:|---:|
| 1D Dilated-CNN Only（单模态基线） | 99.65% | 98.52% | 97.04% | 62.77% |
| **PhysVLM-Bearing（门控融合 + 对比对齐）** | **99.38%** | **99.45%** | **98.91%** | **68.81%** |

在 0 dB 与 -5 dB 强噪声下，双流门控融合相对纯一维基线分别提升 **+1.87%** 与 **+6.04%**。

![SNR Robustness](assets/fig1_snr_robustness.png)

### 2. 小样本泛化能力（每类仅 5 / 20 / 50 条标注样本）

| 标注规模 | 模型配置 | Clean 准确率 | 5 dB 准确率 | 0 dB 准确率 | -5 dB 准确率 |
|---|---|---:|---:|---:|---:|
| 5-shot（20 样本） | 1D Only | 63.55% | 61.75% | 49.63% | 28.62% |
| **5-shot（20 样本）** | **PhysVLM-Bearing** | **64.95%** | **63.31%** | **52.12%** | **32.36%** |
| 20-shot（80 样本） | 1D Only | 77.23% | 78.91% | 69.75% | 43.59% |
| **20-shot（80 样本）** | **PhysVLM-Bearing** | **81.44%** | **82.46%** | **73.88%** | **46.35%** |
| 50-shot（200 样本） | 1D Only | 97.78% | 97.35% | 90.64% | 50.06% |
| **50-shot（200 样本）** | **PhysVLM-Bearing** | 95.71% | 93.37% | 83.78% | **53.72%** |

在每类 20 条样本的少样本设定下，双流融合在 Clean、5 dB、0 dB 与 -5 dB 下全线领先纯波形基线 **+2.76% ~ +4.21%**。

![Few-Shot Generalization](assets/fig3_fewshot_curve.png)

### 3. 门控模态权重与特征空间可视化

| 不同信噪比下的门控权重分布 | 特征空间 t-SNE 可分性 |
|---|---|
| ![Gate Adaptation](assets/fig2_gate_adaptation.png) | ![t-SNE Feature Space](assets/fig4_tsne_space.png) |

### 4. 双通道中文智能诊断 Demo 实测（0 dB 强噪声工况）

运行 `python -m src.diagnose_demo --snr 0dB --index 3`（结果落盘于 [results/demo_diagnosis_sample.json](results/demo_diagnosis_sample.json)）：

- **真实类别**：滚动体故障 (Ball Fault)
- **判别通道输出**：滚动体故障 (Ball Fault)（校准置信度 **`99.93%`**，低置信度预警 `False`）
- **门控权重分配**：1D 波形分支 `59.38%` | VLM-CWT 视觉分支 `40.62%`
- **Hilbert 物理指标**：高频共振带能量占比 `77.96%`，边带冲击指数 `14.50`，主调制频率 `23.44 Hz`，频谱平坦度 `0.41`
- **解释生成通道（Qwen3-VL-2B 原生多模态报告）**：
  > **1. 故障结论与可信度**：判定为滚动体故障，置信度 99.93%，高可信度。
  > **2. 物理机理与模态归因**：高频共振带能量占比高（77.96%），主调制频率 23.4 Hz，表明存在滚动体疲劳裂纹，导致高频振动。
  > **3. 分级运维建议**：立即停机检查，更换轴承，降低运行负荷，延长寿命。

![0 dB Noisy Ball Fault CWT Sample](results/demo_cwt_sample.png)

---

## 目录结构

```text
PhysVLM-Bearing/
├── configs/default.yaml              # 数据划分、CWT、模型与训练超参数配置
├── src/
│   ├── data/
│   │   ├── splits.py                 # 块隔离 + 1024 点缓冲带无泄露切分
│   │   ├── cwt_gpu.py                # GPU 加速 Morlet CWT 时频图生成
│   │   ├── prepare_cache.py          # 视觉特征与包络物理特征离线缓存
│   │   └── dataset.py                # 多模态 Dataset 与在线加噪加载
│   ├── physics/envelope.py           # Hilbert 包络谱与物理提示词构造
│   ├── models/
│   │   ├── vlm_vision.py             # Qwen3-VL 原生视觉编码器封装
│   │   └── physvlm.py                # 双流门控融合、对比对齐与 LoRA 分类头
│   ├── eval/
│   │   ├── train_ablation.py         # 主训练、消融与小样本实验入口（支持断点续跑）
│   │   └── visualize.py              # 实验图表与 t-SNE 可视化生成
│   └── diagnose_demo.py              # 单样本判别与中文诊断报告生成演示
├── results/experiment_summary.json   # 实验汇总指标
└── assets/                           # 实测结果图表
```

---

## 快速运行

在 `configs/default.yaml` 中将 `data.csv_root` 和 `model.vlm_model_root` 指向本地 CWRU CSV 目录与 `Qwen3-VL-2B-Instruct` 权重目录：

```bash
pip install -r requirements.txt

# 1. 生成无泄露切分与多模态特征缓存
python -m src.data.prepare_cache --config configs/default.yaml

# 2. 训练主模型、消融及小样本实验（支持中断续跑）
python -m src.eval.train_ablation --suite full_only
python -m src.eval.train_ablation --suite fewshot --epochs 4
python -m src.eval.train_ablation --suite ablation --epochs 4

# 3. 绘制结果图表与单样本中文诊断演示
python -m src.eval.visualize
python -m src.diagnose_demo --snr 0dB --index 0
```
