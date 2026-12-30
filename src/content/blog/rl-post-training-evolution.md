---
title: LLM 强化学习后训练五年演化：从 RLHF 到 Agentic RL
description: 一条主线讲清 2022–2026 年 LLM 后训练的全部关键演化——RLHF、DPO、GRPO、2025 修复、Agentic RL，直到 Kimi K3 的完整配方。
pubDate: 2026-12-30
lang: zh
tags: [强化学习, LLM, 后训练]
---

> 本文是对英文博客 *A Primer on RL-Post-Training for LLMs* 的中文学习笔记：按我自己的理解重新组织，只保留主干推理与关键公式，细节以原文为准。配合我此前的 [强化学习知识脉络](/blog/rl-knowledge-map/) 阅读——那篇是地图，这篇是地图上"后训练"这一块的放大镜。

## 0. RL 在训练管线中的位置

预训练教会模型"预测下一个 token"，SFT 教会它"模仿理想回答"，而 **RL 阶段教会它"从自己生成的反馈中变强"**——这个收益不局限于训练任务，会迁移到未见过的任务上。

2022 年，反馈主要来自人类偏好；到 2026 年，反馈已经可以是包含**数千次工具调用的完整轨迹**，奖励信号直接告诉你任务完成了没有。五年演化就发生在这中间。

整个演化可以压缩成三个问题：

- **Reward：谁来给回答打分？**
- **Advantage：比什么更好？**
- **Reuse：一批 rollout 能走多少步梯度？**

## 1. 地基：把 LLM 看成一个策略

RL 后训练在两个阶段间交替：**rollout**（从当前策略采样回答）与 **update**（策略梯度更新）。目标是最大化期望奖励：

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\,[R(x, y)]
$$

REINFORCE（Williams, 1992）给出梯度估计：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta}\left[\sum_{t=1}^{T} A_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

对 LLM 的映射：**状态** = prompt + 已生成 token；**动作** = 下一个 token；**回合** = 一次完整回答。优势 $A_t$ 对终局奖励就是 $R(x,y) - b(s_t)$（$b$ 是与动作无关的基线）。正优势强化采样到的 token，负优势抑制它。代码就一行：

```python
loss = -(advantage.detach() * logp).sum()
```

五年里所有的"新算法"，本质上都在回答：**奖励从哪来、优势怎么估、采样和训练的偏差怎么算**。

## 2. RLHF（2022）：把人类偏好变成奖励

InstructGPT（OpenAI, 2022）确立的三阶段管线：

1. **SFT**：预训练模型用"prompt + 人类示范回答"做普通 next-token 微调，得到初始策略；
2. **奖励模型（RM）**：让模型对一个 prompt 生成 4–9 个回答，标注员排序，训练一个把输出层换成标量头的 LM 来打分。损失是成对偏好：

```python
def reward_model_loss(rm_winner, rm_loser):
    return -F.logsigmoid(rm_winner - rm_loser).mean()
```

3. **PPO 强化**：用 RM 给策略的回答打分训练。每个 token 额外带 KL 惩罚 $-\beta \cdot \log(\pi / \pi_{SFT})$，防止偏离太远。

```python
def ppo_loss(lp, lp_old, adv, values, returns, m, eps=0.2):
    ratio = (lp - lp_old).exp()
    policy = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
    critic = (values - returns) ** 2
    return ((-policy + 0.5 * critic) * m).sum() / m.sum()
```

关键件：**ratio**（同一 token 在训练权重下的概率相对采样时变了多少，首步恰为 1）；**clip**（eps=0.2：token 概率沿优势方向移动超过 20% 就零梯度，于是一批 rollout 可以安全多走几步）；**critic + GAE**（价值网络预测"从这里走到终局的期望奖励"，优势 = 实际比预测好多少）。

**代价**：四个网络（策略、RM、critic、参考模型）的显存与算力开销；更重要的是 RM 只是偏好的近似，过度优化会催生 **reward hacking**——分数上涨而质量不涨。KL 正则只是缓解。

## 3. DPO（2023）：跳过奖励模型

既然偏好对就摆在数据里，能不能直接优化策略？DPO 把 KL 正则化的奖励最大化问题**闭式重写**成监督式的偏好优化目标——RM、critic、在线 rollout 全部消失：

```python
def dpo_loss(lp_w, lp_l, ref_w, ref_l, beta=1.0):
    return -F.logsigmoid(beta * ((lp_w - ref_w) - (lp_l - ref_l))).mean()
```

直觉：`lp_w - ref_w` 是策略让"更优回答"变得比参考模型更可能的幅度，即**隐含奖励**；损失让隐含奖励差距拉大。注意它和 RM 损失结构完全同型——差别只在分数的来源（对数概率比 vs 学出来的标量头）。且两条回答都在数据集里，两次前向就能算损失，**零生成成本**。

**局限**：离线数据固定，策略无法探索新回答并获取反馈。Llama 3（2024）用"多轮收集新偏好数据 + 多轮 SFT/DPO"部分缓解，还发现 DPO 在大规模下比 PPO 更省且更好——但面对数学、代码这类**正确性可程序化验证**、解法多样的任务，离线偏好数据仍然不够。

于是问题变成：能不能让**验证器**直接当奖励，让策略自由探索？

## 4. RLVR + GRPO（2024–25）

**RLVR**（Tülu 3, AI2, 2024.11）：代码跑测试用例、数学对答案——验证结果直接当奖励，学出来的 RM 被彻底绕开。

**GRPO**（DeepSeek）解决的是另一半：PPO 的 critic 开销。 intuition：对同一个题采样 $G$ 个回答，二值奖励 $[1,0,1,0]$ 的均值 0.5 本身就是该 prompt 期望奖励的蒙特卡洛估计——**拿它当基线，critic 就不需要了**：

$$
A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G) + \varepsilon}
$$

结果奖励会摊给回答里的每个 token。以 $17 \times 24$ 为例：四个回答 $[1,0,1,0]$，组均值 0.5、样本标准差 0.577，优势 $\approx[\,+0.866,\,-0.866,\,+0.866,\,-0.866\,]$。ratio 与 clip 部分与 PPO 完全一致：

```python
def grpo_loss(lp, lp_old, r, m, eps=0.2):
    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    A = adv[..., None]
    ratio = (lp - lp_old).exp()
    surr = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A) * m
    return -(surr.sum(-1) / m.sum(-1)).mean()
```

代价转移到推理侧：每个 prompt 要生成 $G$ 条回答（DeepSeekMath 用 64，R1-Zero 用 16）。另一个坑：**组内奖励全同（全对/全错）时优势全零**，整组算力白烧——这正是 2025 修复的靶子。

## 5. 2025 修复三连

1. **动态采样（DAPO）**：过量采样 prompt，过滤掉正确率 0% 或 100% 的组，补采到有效批满。不减生成开销，但保住有效批大小——对 AIME 2024 的 avg@32 从 42% 拉到 50%。
2. **熵坍缩**：训练推进中策略分布越来越尖，模型反复采样相似轨迹，探索能力枯竭。DAPO 发现 PPO 继承的 clip 是元凶之一：放宽上裁剪阈值（`eps_high` > `eps_low`）能保住熵与多样性。
3. **CISPO**（MiniMax-M1, 2025.6）：换一种裁剪哲学。DAPO 放宽阈值后，正优势 token 一旦 ratio 超上限，梯度仍然归零。CISPO 回到未裁剪目标 $\rho_t A_t$ 的梯度形式——$\rho_t$ 本质是 REINFORCE 梯度上的权重——于是直接**对权重裁剪、对策略求梯度**：

```python
ratio = (lp - lp_old).exp()
w = ratio.detach().clamp(max=1 + eps_is_high)
loss = -(w * A * lp * m).sum() / m.sum()
```

`detach` 是精髓：IS 权重作为常数参与反向，即使被裁剪，梯度仍然流过 `lp`——限制单 token 的梯度幅度，但不抹掉学习信号。

## 6. Agentic RL（2025–26）

前面的 rollout 是"一问一答"；Agentic RL 让模型**持有工具、与环境多轮交互**：跑测试、读报错、改代码，整个交互序列构成轨迹，终局由隐藏测试判定奖励。

形式上只有两处变化：状态扩展为 $s_t = (x, a_1, o_1, \dots, a_{t-1}, o_{t-1})$（动作与**环境观测**交替进入上下文）；梯度只记**动作** token 的 log-prob——观测影响下一步动作，但不直接进策略梯度：

```python
guess = dist.sample()
obs = env.step(guess)   # HIGHER / LOWER / FOUND
ctx.extend([guess, obs])
lps.append(dist.log_prob(guess))   # 只有 guess 进梯度
```

### 规模化的工程问题

Kimi K2（2025.7）为 coding RL 建了 1 万+ 并发沙箱；K3 训练累计创建约 5120 万个沙箱。慢 rollout 拖死整批是核心矛盾：

- **异步训练**（AReaL）：rollout 生成与训练解耦；
- **部分 rollout**（Kimi K3）：把未完成轨迹的沙箱状态 checkpoint，下一轮续跑（Firecracker microVM，恢复延迟低至毫秒级）。

副作用：轨迹生成期间策略在变，IS ratio 在首个梯度更新之前就偏离 1。Kimi K2.5 / SAO 用**双侧硬掩码**——ratio 落在区间外（无论优势正负）直接丢弃该 token 的梯度贡献。

### 信用分配：一次奖励，摊给谁？

几千次工具调用、一笔终局奖励，怎么摊？

1. **轨迹级**（Kimi K3 沿用）：$A_i = R_i - \bar{R}$——成功轨迹里的每个 token（包括中途的"错误探索"）都拿正优势。k1.5 的辩护：错误中间步若随后被纠正，本身是有价值的探索；
2. **请回 critic**（SAO，2026，GLM-5.2）：组均值要等最慢的 rollout，异步训练下等待让轨迹越攒越陈旧；SAO 每个 prompt 只采一条轨迹、用 critic 估基线，彻底斩断依赖；
3. **步级**（GiGPO）：跨轨迹比较**同一环境状态**下的动作回报，步级优势与轨迹级优势加权相加：$A_{i,t} = A_i^{\mathrm{epi}} + \omega A_{i,t}^{\mathrm{step}}$。

## 7. Kimi K3（2026）：五年演化的集大成

三阶段后训练管线：

1. **SFT**：用前代 Kimi 专家模型生成轨迹 + 多轮验证与人工标注（回到第 4 节的逻辑：好初始化避免整组全错、优势全零）；
2. **九专家策略**：三个域（通用推理 / 通用 Agent / 编码 Agent）× 三档推理力度（max/high/low），共九个专家模型；超 token 预算的轨迹奖励记 −1。奖励设计值得细看：GPU kernel 优化按"数值容错 0 / 打平专家 0.5 / 逼近硬件 roofline 趋近 1"连续打分；开放任务由 agentic RM 先生成评分 rubric 再逐候选评估、配对比较得组内奖励。

策略损失（K2.5 版式）：

```python
def kimi_loss(lp, lp_old, r, m, lo, hi, reg):
    adv = (r - r.mean(dim=1, keepdim=True))[..., None]   # 只减均值，不做 std 归一
    log_ratio = lp - lp_old.detach()
    policy = log_ratio.exp().clamp(lo, hi) * adv          # 区间外零梯度（双侧）
    penalty = reg * log_ratio.square()                    # 平方 log-ratio 惩罚
    return ((penalty - policy) * m).sum() / m.sum()
```

与 PPO 的三个差异：**无 min**——ratio 出区间即零梯度（双侧，不论优势符号）；**正则换血**——KL 的参考从冻结的 SFT 模型换成 old policy，`log_ratio²` 即使在裁剪区外也持续产生梯度；这两点合起来专门对付异步训练中的**陈旧 rollout**。K3 把轨迹级基线一直用到数千工具调用的任务上。

3. **MOPD 多教师在线蒸馏**（源自 MiMo-V2-Flash）：学生自己生成轨迹，按域与力度选一个专家当老师，**逐 token 打分**——老师给采样 token 的概率高于学生就奖励、低于就惩罚。每个 token 有独立奖励，第 6 节的信用分配问题在这里不存在。同一道题这一轮跟 low-effort 老师学、下一轮跟 max-effort 老师学，九个专家的能力最终合体进一个模型，推理时还能用"推理力度"旋钮调节。

## 8. 2022 → 2026，变的是什么

| | 2022（RLHF） | 2026（Kimi K3） |
| --- | --- | --- |
| 奖励来源 | 人类偏好 → 学出的 RM | 可验证器 + rubric RM + 教师 token 分 |
| 基线/优势 | critic + GAE | 组均值（去 std）或 critic（SAO） |
| 回合长度 | 一问一答 | 数千工具调用、百万级上下文 |
| 采样/训练关系 | 同步、勉强多步 | 异步 + 沙箱 checkpoint、IS 偏差常态化 |
| 稳定性手段 | KL 对 SFT | 双侧裁剪 + 平方 log-ratio 对 old policy |

不变的内核依然是第 1 节那行 REINFORCE：`-(A · logp)`。五年工程演化，全部长在"奖励从哪来、优势怎么估、偏差怎么算"这三个问题上——和你我在 [目标函数方法论](/blog/objective-function-methodology/) 里写的是同一件事：**先想清楚要什么梯度行为，再找公式实现它**。

## 参考

- 原文：*A Primer on RL-Post-Training for LLMs*（本文的主要整理来源，建议替换为原文链接与作者名）
- InstructGPT（[本站 PDF](/papers/instructgpt.pdf)）· PPO（[本站 PDF](/papers/ppo.pdf)）· DPO（[本站 PDF](/papers/dpo.pdf)）· GRPO / DeepSeekMath（[本站 PDF](/papers/deepseekmath-grpo.pdf)）
- 相关文章：[强化学习知识脉络](/blog/rl-knowledge-map/) · [目标函数构造方法论](/blog/objective-function-methodology/) · [大模型论文地图](/blog/llm-paper-map/)
