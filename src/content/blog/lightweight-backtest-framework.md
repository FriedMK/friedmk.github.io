---
title: 用 pandas 写一个 300 行的轻量回测框架
description: 不用造轮子造太重 —— 一个事件驱动与向量化折中的迷你回测框架设计。
pubDate: 2026-11-30
lang: zh
tags: [技术, Python, 回测]
---

市面上的回测框架（backtrader、vnpy、qlib）都很强，但研究因子时它们经常"重"得碍事。
研究阶段我真正需要的只有三样东西：**信号 → 持仓 → 净值**，外加一个诚实的成本模型。
于是花一个周末写了个 300 行的迷你框架，记一下设计取舍。

## 向量化 vs 事件驱动

- 向量化快但容易引入前视偏差（shift 忘了写就是经典事故）
- 事件驱动严谨但慢、代码量大

我的折中：**信号向量化生成，成交逐 bar 模拟**。信号是纯函数式的 DataFrame 运算，
成交环节则显式循环，处理开盘/收盘成交、涨跌停、手续费与滑点。

## 核心接口

```python
class Backtest:
    def __init__(self, data: pd.DataFrame, cost_bps: float = 10):
        self.data = data              # OHLCV, MultiIndex (date, symbol)
        self.cost_bps = cost_bps      # 单边成本，基点

    def run(self, signal: pd.DataFrame) -> pd.Result:
        """
        signal: 与 data 对齐的目标持仓（-1 ~ +1 的权重）
        成交价 = 次日开盘，净值按每日收盘估值
        """
```

关键约定只有一条：**signal[t] 只能使用 t-1 及之前的信息**。框架在入口处强制
`signal = signal.shift(1)`，从物理上消灭最常见的前视偏差。

## 净值计算

我用最朴素的简单累加方式（非复利），每天一个净值点：

```python
daily_ret = (pos * px.pct_change()).sum(axis=1) - cost
nav = (1 + daily_ret).cumprod()          # 若要复利
nav = daily_ret.cumsum()                  # 我实际用的：简单累加
```

简单累加的好处：每期的收益贡献可以直接相加、回撤口径直观、因子归因时不用考虑路径依赖。
研究期够用了。

## 刻意不做的事

- 不做实时行情、不做实盘对接 —— 研究工具就该短命
- 不做复杂的订单类型 —— 只有"次日开盘全仓调仓"一种
- 不做参数优化模块 —— 优化是过拟合的入口，逼自己手动 grid search，反而会多想一层

## 教训

写完才发现，300 行里有 150 行在处理数据对齐（停牌、上市、退市、复权）。
回测框架的复杂度从来不在于"回测"，而在于数据清洗。这大概也解释了为什么
开源框架都那么重 —— 它们吞下的脏数据种类比我多得多。

代码整理后放在 [GitHub](https://github.com/friedmk)（占位链接，整理中）。
