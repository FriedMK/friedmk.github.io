---
title: 强化学习知识脉络：从 MDP 到 PPO
description: 把散落在各处的算法串成一条主线——MDP、价值函数、贝尔曼方程、三大范式与贯穿始终的核心问题。
pubDate: 2026-12-14
lang: zh
tags: [强化学习, 机器学习, 笔记]
---

学强化学习时很容易陷入算法的海洋：Q-learning、SARSA、DQN、REINFORCE、A2C、DDPG、TD3、SAC、PPO、GRPO……每个算法看起来都像一座孤岛。但它们其实在回答同一条主线上的几个问题。这篇是我自己梳理的脉络，把最核心的概念钉在主线上，算法只是主线上的注脚。

## 1. 问题定义：MDP

强化学习的世界观很简单：**智能体在每一步观察到状态 $s$，选择动作 $a$，环境反馈奖励 $r$ 并转移到新状态 $s'$**。整个交互过程被形式化为马尔可夫决策过程（Markov Decision Process），五元组：

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$$

- $\mathcal{S}$：状态集合
- $\mathcal{A}$：动作集合
- $P(s'|s,a)$：状态转移概率（环境的规则）
- $R(s,a)$：奖励函数（环境给的行为评价）
- $\gamma \in [0,1)$：折扣因子，衡量"未来的奖励现在值多少"

支撑一切推导的假设是**马尔可夫性**：未来只依赖当前状态，与历史路径无关。看起来是个简化，它对很多真实问题并不成立，但"有信息量的历史都已经编码进了 $s$"这个设定让我们能把整个问题写成一个干净的递推。

强化学习的目标：找到一个**策略** $\pi(a|s)$，最大化期望累积折扣回报：

$$G_t = \sum_{k=0}^{\infty} \gamma^k \, r_{t+k+1}$$

到这里，问题的定义就完了。剩下的一切都是"怎么解它"。

## 2. 核心概念链

一条主线贯穿始终：

**策略 → 交互 → 回报 → 价值 → 改进策略 →（循环）**

### 策略 $\pi$

行为的准则，从状态到动作的映射（确定性 $\pi(s)$）或分布（随机性 $\pi(a|s)$）。RL 学的就是它。

### 价值函数：对长期收益的预期

- **状态价值** $V^\pi(s)$：在状态 $s$ 出发、之后一直遵循 $\pi$，期望回报是多少
- **动作价值** $Q^\pi(s,a)$：在 $s$ 先执行 $a$、之后遵循 $\pi$，期望回报是多少
- **优势** $A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$：这个动作比平均水准好多少

$V$ 回答"处境好不好"，$Q$ 回答"这么走好不好"，$A$ 把两者相减，直接度量单个动作的相对价值——后面会看到，$A$ 是现代算法真正在用的量。

### 贝尔曼方程：数学心脏

价值函数的定义是递归的——一个状态的价值取决于下一个状态的价值。把 $G_t$ 展开取期望就得到**贝尔曼方程**：

$$V^\pi(s) = \mathbb{E}_\pi \left[ r + \gamma V^\pi(s') \right]$$

以及它的最优版本（贝尔曼最优方程）：

$$V^*(s) = \max_a \mathbb{E} \left[ r + \gamma V^*(s') \right]$$

**几乎所有 RL 算法都是在用不同方式求解这两个方程。** 值迭代、策略迭代是动态规划式的精确解法；Q-learning 是采样式的随机近似；DQN 是用神经网络近似求解。算法千差万别，求解对象从未变过。

### 探索 vs 利用

RL 特有的两难：已知的好路（利用）和没走过的路（探索），走哪个收益期望更高？$\varepsilon$-greedy、熵正则化、UCB、内在好奇心，都是在回答这个问题。这一矛盾没有标准答案，只有不同场景下的权衡。

## 3. 三大学习范式

### 3.1 基于价值（Value-based）

思路：**不学策略，直接学 $Q^*(s,a)$**，策略从 Q 表里查出来（$\arg\max$）。

代表是 Q-learning，核心是时序差分（TD）更新——用"当前估计"去修正"当前估计"：

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

- **Q-learning**：表格时代的经典，off-policy
- **DQN**：Q-learning + 深度网络，用**经验回放**打破数据相关性、**目标网络**稳定训练目标

特点：样本效率高（旧数据可反复利用），但原生只支持离散动作。

### 3.2 基于策略（Policy-based）

思路：**把策略直接参数化为 $\pi_\theta(a|s)$**，沿着策略梯度做上升。策略梯度定理给出方向：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a|s) \cdot A^\pi(s,a) \right]$$

- **REINFORCE**：用蒙特卡洛完整回报代替 $A$，无偏但方差巨大
- 加一个 baseline $b(s)$（通常就是 $V(s)$）能把方差大幅压低，而不改变梯度期望——这就是优势函数的来历

特点：天然支持连续动作和随机策略，但样本效率低、对步长极其敏感——一步走太大，策略可能直接崩掉。

### 3.3 Actor-Critic：合体

演员（actor）= 策略网络，负责行动；评论家（critic）= 价值网络，负责打分。critic 提供低方差的价值估计作为 advantage，actor 用它更新自己。

现代主流算法几乎都在这个框架下：

| 算法 | 关键改进 | 一句话 |
|---|---|---|
| A2C | 并行的 advantage 更新 | Actor-Critic 的标准形态 |
| PPO | 截断重要性采样比 $\text{clip}\,\rho$ | 限制每次更新的步幅，稳定到成为 LLM RLHF 的默认选择 |
| SAC | 最大熵目标 | 主动鼓励探索，样本效率与鲁棒性兼得 |
| GRPO | 组内相对奖励做 baseline | 去掉 critic 的 PPO 简化版，出自 DeepSeekMath，现为 LLM RL 主流 |

### 三范式速查

| | 学什么 | 动作空间 | 样本效率 | 代表 |
|---|---|---|---|---|
| 基于价值 | $Q^*(s,a)$ | 离散 | 高 | Q-learning, DQN |
| 基于策略 | $\pi_\theta$ | 连续+离散 | 低 | REINFORCE |
| Actor-Critic | 两者都学 | 连续+离散 | 中 | PPO, SAC |

## 4. 贯穿始终的四个问题

不管读哪篇论文，都在回应这几个问题：

**On-policy vs off-policy**：训练数据是当前策略刚产生的（on-policy），还是旧策略留下的可以反复用的（off-policy）？前者稳定但费数据，后者省数据但引入偏差。PPO 是 on-policy，Q-learning/DQN/SAC 是 off-policy。

**Model-free vs model-based**：要不要学一个环境模型 $P(s'|s,a)$，用它来"在脑内模拟"未来？model-based 样本效率潜力大（AlphaGo 的 MCTS 就是典型），但模型误差会累积。

**Deadly triad**：函数近似 + 自举（bootstrap）+ off-policy 三者同时出现时，训练理论上可能发散。DQN 的目标网络、SAC 的 various 技巧，本质上都是对这个组合的修补。

**信用分配（credit assignment）**：一盘棋赢了，功劳算给哪几步？$\gamma$ 的取值、TD 的 $\lambda$-return、蒙特卡洛与 TD 之争，都在处理"延迟奖励归因"。

## 5. 与 LLM 时代的衔接

今天 RL 最热的战场是 LLM 后训练。RLHF 把"对齐人类偏好"转述为 RL 问题：策略 = 语言模型，动作 = 生成 token，奖励 = 奖励模型的打分，再用 PPO/GRPO 更新。DeepSeek-R1 进一步展示了纯规则奖励（答案对错）下的推理能力涌现——RL 的老框架，接上了新对象。

## 6. 学习路径建议

1. Sutton & Barto《Reinforcement Learning: An Introduction》前 6 章，手推 MDP → 贝尔曼方程
2. 手写 tabular Q-learning 跑通 FrozenLake / CartPole
3. 读 DQN（Nature 2015），复现 Atari
4. REINFORCE → A2C → PPO，照着 OpenAI Spinning Up 走一遍
5. 之后再进 RLHF / GRPO，或者进自己领域（比如市场交互）的应用

先跑稳定的 baseline，再做改动——这条纪律在 RL 里比任何算法技巧都值钱。

## 参考

- Sutton & Barto, *[Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)* (2nd ed.)
- Mnih et al., *[Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236)*, Nature 2015
- Schulman et al., *[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)*, 2017
- Shao et al., *[DeepSeekMath: Pushing the Limits of Mathematical Reasoning](https://arxiv.org/abs/2402.03300)*, 2024
- OpenAI, *[Spinning Up in Deep RL](https://spinningup.openai.com/)*
