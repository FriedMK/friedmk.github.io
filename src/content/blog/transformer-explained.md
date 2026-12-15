---
title: Transformer 从头讲：从注意力机制到现代 LLM 架构
description: 一篇自底向上的 Transformer 全解——从 RNN 的困境讲到注意力，拆开每一个组件的公式与理由，再延伸到 GPT-2 与 LLaMA 的现代模块件。
pubDate: 2026-12-15
lang: zh
tags: [Transformer, 大模型, 注意力]
---
最开始讲一下感悟的话就是，序列建模是一个比较想当然的思路，因为人用笔写句子都是从左往右按顺序写。但是实际上人也并不是从左往右在脑海中生成这个句子的，生成句子的时候天然就有关联到各个成分。


## 1. 问题起源：序列建模的困境

Transformer（2017）出现之前，序列建模的主流是 RNN / LSTM。它们把句子当成一串顺序读入的状态：

$$
h_t = f(h_{t-1}, x_t)
$$

这个递归结构带来两个无法回避的问题：

1. **串行依赖**：$h_t$ 必须等 $h_{t-1}$ 算完，GPU 的并行能力完全用不上，训练慢；
2. **长程依赖衰减**：信息要经过 $O(T)$ 步传播才能从第 1 个词走到第 100 个词，路径越长遗忘越严重。

Transformer 的回答是釜底抽薪：**放弃递归，让任意两个位置直接建立连接**。信息传播路径从 $O(T)$ 缩到 $O(1)$，整个序列可以一次并行计算。代价是每层 $O(T^2)$ 的计算量——用平方的代价买常数路径，在算力便宜、数据爆炸的时代是一笔划算的交易。

## 2. 注意力：从"锦上添花"到主角本身

注意力并非 Transformer 原创。它最初（Bahdanau 2014）是给 RNN 机器翻译打的补丁：编码器把整句压成一个固定向量，信息瓶颈严重，于是让解码器在每一步"回头看"编码器的全部隐藏状态，按相关程度加权取用。

一般化的注意力可以写成**查询（Query）对一组键值对（Key-Value）的软检索**：

$$
\text{Attention}(Q, K, V) = \sum_i \alpha_{i}\, V_i, \qquad
\alpha_i = \frac{\exp(q \cdot k_i / \sqrt{d_k})}{\sum_j \exp(q \cdot k_j / \sqrt{d_k})}
$$

直觉上这是一个**软字典**：普通字典里，一个 key 精确匹配一个 value；注意力里，query 和所有 key 算相似度，按相似度加权混合所有 value。相似度越高的条目，贡献越大。

Transformer 的关键一步：**既然注意力这么好用，干脆把 RNN 扔掉，只用注意力来建模序列**——这就是论文标题《Attention Is All You Need》的含义。

## 3. 自注意力（Self-Attention）

### 3.1 Q、K、V 从哪来

让序列中的每个 token 同时扮演三个角色：把自身向量 $x$ 分别乘三个矩阵，得到查询、键、值：

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

- **Q（我要找什么）**：当前 token 发出的询问；
- **K（我是什么标签）**：每个 token 提供给别人检索的"索引"；
- **V（我的实际内容）**：匹配成功后真正传递的信息。

完整公式（单头）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

矩阵形式一共有三个 $O(T^2)$ 的中间量：$QK^\top$ 是 $T\times T$ 的注意力分数矩阵——这就是"任意两位置直接连接"在数学上的样子，也是长文本计算量平方增长的根源。

### 3.2 为什么除以 $\sqrt{d_k}$

这是一个值得亲手推一遍的细节。设 $q, k \in \mathbb{R}^{d_k}$ 的分量独立、零均值、方差为 1，则内积

$$
q \cdot k = \sum_{i=1}^{d_k} q_i k_i \quad\Rightarrow\quad \text{Var}(q \cdot k) = d_k
$$

方差随维度线性增长。不缩放的话，内积幅度很大，softmax 会进入饱和区——最大项拿走几乎全部概率，梯度趋近于零。除以 $\sqrt{d_k}$ 恰好把方差归一到 1，让 softmax 保持"软"的状态。

### 3.3 因果掩码

语言模型的训练目标是预测下一个词，位置 $t$ 不允许看到 $t$ 之后的任何信息。实现上在 softmax 之前把分数矩阵的上三角填 $-\infty$：

$$
\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V, \qquad
M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

$-\infty$ 经 softmax 后权重严格为 0，"未来"被干净地屏蔽。

### 3.4 多头注意力

一组 $Q,K,V$ 只能提出一类问题。多头机制把 $d_{model}$ 拆成 $h$ 个子空间，各自独立做注意力，再拼接投影回去：

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$
$$
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O
$$

每个头有自己的头维度 $d_k = d_{model}/h$，总计算量与单头全维相当。实测中不同头确实学会了分工：有的追踪句法（主谓一致），有的处理指代（"它"→先行词），有的只关注位置模式。注意力的"委员会"结构由此而来。

## 4. 完整架构

### 4.1 输入：嵌入 + 位置编码

token id 先经嵌入矩阵变成向量，但此刻序列还是"一袋无序的词"——注意力本身对位置不敏感（它是集合运算），必须显式注入顺序信息。原论文用正弦位置编码：

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
$$

妙处在于：$PE_{pos+k}$ 可以写成 $PE_{pos}$ 的线性函数（旋转矩阵作用），模型因此能相对容易地学到**相对位置关系**；且不依赖训练长度，理论上可外推。现代 LLM 的 RoPE 把这个思想推得更远——直接在注意力内旋转 Q/K，见 [...论文地图](/blog/llm-paper-map/) 第 3 节。

### 4.2 前馈层（FFN）

注意力之后接一个逐位置的两层全连接网络：

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)W_2 + b_2
$$

先扩张 4 倍再压缩回去。注意 FFN 对每个位置**独立**作用——所以 Transformer 的分工非常清晰：**注意力负责跨位置通信，FFN 负责逐位置计算**。后续研究表明模型的"事实知识"主要存储在 FFN 权重中，它占了每层约 2/3 的参数。

### 4.3 残差与 LayerNorm

每个子层都包上残差与归一化。原始论文是 Post-LN：

$$
x = \text{LN}(x + \text{Sublayer}(x))
$$

残差让每个子层只学"修正量"，梯度可以沿加法直通；但 Post-LN 的主干上串着归一化，深层训练不稳定。GPT-2 起改为 **Pre-LN**：

$$
x = x + \text{Sublayer}(\text{LN}(x))
$$

归一化挪进子层入口，残差主干成为一条干净的"高速公路"——这是 Transformer 从 12 层扩展到近百层的最关键改动之一。

### 4.4 一层 Block 的完整公式

$$
\begin{aligned}
x &= x + \text{MultiHead}(\text{LN}(x)) \\
x &= x + \text{FFN}(\text{LN}(x))
\end{aligned}
$$

整个模型 = 嵌入层 + $N$ 个这样的 Block + 最后的 LN + 输出投影。结构**均匀且完全可堆叠**——没有为深度做任何特殊设计，功能分工（浅层词法、中层语法、深层语义）在训练中自发涌现。

## 5. 训练：一个目标，T 个监督信号

训练目标只有一句话：**给定前缀，预测下一个 token**。

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log\, p_\theta(x_t \mid x_{<t})
$$

得益于因果掩码，一次前向传播中所有 $T$ 个位置**同时**产生预测和损失——"猫坐在垫子上"一句话就提供了 5 个训练信号。这是 Transformer 相对 RNN 的决定性效率优势：RNN 一步一算，Transformer 一次算完全部。

## 6. 复杂度账本

| 模型 | 每层计算量 | 串行步数 | 最大信息路径 |
| --- | --- | --- | --- |
| RNN | $O(T \cdot d^2)$ | $O(T)$ | $O(T)$ |
| Self-Attention | $O(T^2 \cdot d)$ | $O(1)$ | $O(1)$ |

路径长度指信息从一个位置传播到另一个位置所经的运算步数——它是长程依赖的代理指标。Attention 用平方计算量换来常数路径与完全并行，在 $T$ 不极端大的场景全面占优；$T$ 极大时的瓶颈（$O(T^2)$ 与 KV 显存）则由 FlashAttention、GQA 等后续工作专门治理（见 [...论文地图](/blog/llm-paper-map/) 第 4 节）。

## 7. 从 Transformer 到现代 LLM

原始 Transformer 是 Encoder-Decoder 结构，为机器翻译设计。今天的 LLM 只保留了 **Decoder 一侧**，并换上了更优的模块件。以 LLaMA 为例，一个 Block 是：

$$
\begin{aligned}
x &= x + \text{Attn}(\text{RMSNorm}(x)) \\
x &= x + \text{SwiGLU}(\text{RMSNorm}(x))
\end{aligned}
$$

与原版逐项对比：

| 组件 | GPT-2（经典） | LLaMA（现代） | 动机 |
| --- | --- | --- | --- |
| 归一化 | LayerNorm | **RMSNorm**：$x / \sqrt{\tfrac{1}{d}\sum x_i^2}\cdot g$ | 去掉均值中心化，省计算，效果不降 |
| 位置编码 | 可学习绝对位置 | **RoPE** | 相对位置、可外推、利于长上下文 |
| FFN | GELU 4 倍扩张 | **SwiGLU**：$W_{down}(\text{silu}(W_{gate}x)\odot W_{up}x)$ | 门控让 FFN 更有表达力 |
| 注意力 KV 头 | MHA | **GQA**（KV 头分组共享） | 压缩 KV Cache，加速推理 |
| 结构 | Encoder-Decoder | **Decoder-only** | 训练管线简单、缩放定律友好 |

Decoder-only 最终胜出的原因可以归结为：目标函数与生成任务完全一致（都是"续写"）；每个位置都有监督信号（密度最大）；架构最简单（没有任何编码器-解码器的协调开销）；推理天然适配 KV Cache。GPT-2 用它证明了 zero-shot 的可能，GPT-3 证明了规模的力量，LLaMA 把完整配方开源——这条线就是 [...论文地图](/blog/llm-paper-map/) 的主轴。

## 8. 推理：自回归生成

训练并行，生成却只能循环：每步把全部历史喂入，取最后一个位置的 logits，按温度/top-k /top-p 采样出下一个词，拼回输入再重复。若每步都重算全部历史，代价是 $O(T^2)$ 次前向——**KV Cache** 解决这个问题：每个 token 的 K、V 一旦算出就不再变化，缓存复用后每步只需对最新一个 token 做注意力。GQA 的价值正是把这张缓存表压到原来的几分之一。

## 9. 总结

把全篇压缩成四句话：

1. **注意力 = 软字典查询**：$\text{softmax}(QK^\top/\sqrt{d_k})V$，用平方代价买常数传播路径；
2. **Transformer = 注意力通信 + FFN 计算 + 残差高速公路** 的均匀堆叠，深度分工自发涌现；
3. **训练只有一个目标**：next token prediction，因果掩码让 $T$ 个位置并行出 $T$ 个监督信号；
4. **现代 LLM = GPT-2 的骨架 + LLaMA 的模块件**（RMSNorm、RoPE、SwiGLU、GQA），缩放定律指引下的工程优化史。

想真正掌握，最好的方式是手写一遍：卡帕西的 nanoGPT 只有 300 行，全部架构就是上面第 4、7 节的公式照抄成代码。

## 参考

- Vaswani et al. 2017, [Attention Is All You Need](/papers/attention-is-all-you-need.pdf)（本站 PDF）
- Radford et al. 2019, [GPT-2](/papers/gpt-2.pdf)；Brown et al. 2020, [GPT-3](/papers/gpt-3.pdf)
- Touvron et al. 2023, [LLaMA](/papers/llama-1.pdf) / [LLaMA-2](/papers/llama-2.pdf)
- Su et al. 2021, [RoPE](/papers/rope.pdf)；Zhang & Sennrich 2019, [RMSNorm](/papers/rmsnorm.pdf)；Shazeer 2020, [SwiGLU](/papers/swiglu.pdf)
- Ainslie et al. 2023, [GQA](/papers/gqa.pdf)；Shazeer 2019, [MQA](/papers/mqa.pdf)；Dao et al. 2022, [FlashAttention](/papers/flash-attention.pdf)
- Lilian Weng, [Attention? Attention!](https://lilianweng.github.io/posts/2023-06-27-attention/)（本文体例参照）
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)（配图版入门）
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT)（300 行参考实现）
- 相关文章：[强化学习知识脉络](/blog/rl-knowledge-map/) · [大模型论文地图](/blog/llm-paper-map/) · [目标函数构造方法论](/blog/objective-function-methodology/)
