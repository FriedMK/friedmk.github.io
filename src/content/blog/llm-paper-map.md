---
title: 大模型论文地图：从 Transformer 到 GRPO
description: 一张 LLM 技术树的文字版——7 大分支、43 篇核心论文，全部可以点击直接阅读 PDF。
pubDate: 2026-12-14
lang: zh
tags: [大模型, 论文, 地图]
---

这张地图把大模型技术的来龙去脉组织成 7 个分支：从一个"原点"（Transformer）出发，沿着规模、模块、系统、对齐、工程、新架构六条线展开。★ 表示该方向的核心必读。所有论文都托管在本站，点击即可阅读 PDF（arXiv / 官方公开版本，仅供学习）。

## 1. 原点：Transformer 基础架构

- **[Attention Is All You Need](/papers/attention-is-all-you-need.pdf)** (2017)：Transformer / 总框架。此后的一切都从这里长出来。
  - **[GPT-1](/papers/gpt-1.pdf)**：确立 Decoder-Only + 自回归预训练范式
  - **[GPT-2](/papers/gpt-2.pdf)**：扩大规模实现 Zero-Shot 能力
  - **[BERT](/papers/bert.pdf)**：Encoder 双向预训练（对比阅读）
  - **[T5](/papers/t5.pdf)**：Encoder-Decoder Text-to-Text 范式

## 2. 预训练规模化（基座团队核心）

**缩放定律 Scaling Laws**

- **[Kaplan 2020](/papers/scaling-laws-kaplan.pdf)**：初代缩放定律，参数优先
- **[Chinchilla](/papers/chinchilla.pdf)** ★：计算量最优版，参数与 Token 配比

**工业基座实践**

- **[GPT-3](/papers/gpt-3.pdf)**：175B，大模型 Few-Shot 涌现
- **[LLaMA-1](/papers/llama-1.pdf)** ★：开源 Decoder 基座开山
- **[LLaMA-2](/papers/llama-2.pdf)**：完整 Base + SFT + RLHF 工业闭环

## 3. 基座模块件改进

**位置编码**

- **[RoPE](/papers/rope.pdf)** ★：旋转位置编码（主流基标配）
- **[ALiBi](/papers/alibi.pdf)**、**[YaRN](/papers/yarn.pdf)**：长上下文外推

**Attention 改进**

- **[MQA](/papers/mqa.pdf)**：多查询注意力
- **[GQA](/papers/gqa.pdf)** ★：分组查询注意力，LLaMA-2/3 标配

**Norm & 激活**

- **[RMSNorm](/papers/rmsnorm.pdf)** ★：简化 LayerNorm
- **[SwiGLU](/papers/swiglu.pdf)**：激活函数

**MoE 稀疏基座**

- **[Switch-Transformer](/papers/switch-transformer.pdf)**：MoE 开山
- **[Mixtral-8x7B](/papers/mixtral.pdf)**：开源 MoE 实践
- **[DeepSeek-MoE](/papers/deepseek-moe.pdf)**：细粒度专家 + 共享专家

## 4. 大规模分布式训练（系统层）

**并行范式**

- **[Megatron-LM](/papers/megatron-lm.pdf)** ★：张量并行、流水线并行
- **[ZeRO](/papers/zero.pdf)** ★：显存分片 Zero-1/2/3

**IO / 显存优化**

- **[Flash-Attention](/papers/flash-attention.pdf)** ★：IO 感知精确计算，长序列训练标配
- **[Flash-Attention-2](/papers/flash-attention-2.pdf)**

## 5. 后训练对齐：Base → 可用模型（PPO 在这里）

**RLHF 链路**

- **[InstructGPT](/papers/instructgpt.pdf)** ★：RLHF 三阶段
  - SFT 监督微调 → RM 奖励模型训练 → PPO 强化微调
  - 其中 PPO 强化微调用的就是 **[PPO](/papers/ppo.pdf)** (1707.06347)——原理见我的[上一篇梳理](/blog/rl-knowledge-map/)

**偏好对齐简化方案（替代 PPO）**

- **[DPO](/papers/dpo.pdf)** ★：Direct Preference Optimization，闭式损失
- **[KTO](/papers/kto.pdf)**、**[IPO](/papers/ipo.pdf)**、**[ORPO](/papers/orpo.pdf)**、**[SimPO](/papers/simpo.pdf)**
- **[GRPO](/papers/deepseekmath-grpo.pdf)** ★：推理大模型时代策略优化（DeepSeekMath 提出）

## 6. 配套工程：数据 / Tokenizer / 评测 / 推理

**预训练数据集构建**

- **[RedPajama](/papers/redpajama.pdf)**、**[Dolma](/papers/dolma.pdf)**：开源预训练数据集

**Tokenizer**

- **[BPE](/papers/bpe.pdf)**：子词切分开山；**[GPT-2](/papers/gpt-2.pdf)** 采用修正版 BPE；**[LLaMA](/papers/llama-1.pdf)** 系采用 **[SentencePiece](/papers/sentencepiece.pdf)**

**评测体系**

- **[MMLU](/papers/mmlu.pdf)** / **[GSM8K](/papers/gsm8k.pdf)**：通用知识与数学基准
- **[LLM-as-Judge](/papers/llm-as-judge.pdf)**：用大模型当裁判
- 数据污染检测：评测可信度的前提（散见于各论文附录）

**推理系统**

- **[PagedAttention / vLLM](/papers/vllm-pagedattention.pdf)** ★：KV 缓存优化
- **[LoRA](/papers/lora.pdf)** / PEFT：参数高效微调

## 7. 前沿新架构（非 Transformer 基座）

- **[Mamba](/papers/mamba.pdf)**：SSM 结构化状态空间模型
- **[Samba](/papers/samba.pdf)**：Transformer + Mamba 混合架构

---

## 阅读建议

不用按顺序通读。推荐两条路径：

- **走基座路线**：1 → 2 → 3 → 4，理解"一个 LLaMA 级别的模型是怎么被造出来的"；
- **走对齐路线**：1 → 5 → [我上一篇 RL 梳理](/blog/rl-knowledge-map/)，理解"Base 怎么变成可用模型"。

每篇先读摘要和图 1，再决定精读还是跳过——地图的价值是让你知道自己在哪，而不是逼你走完每一块。
