---
title: "EAT 精读：量化与 KV 淘汰的耦合、Top-k 稳定性及 MaskSTE 训练"
slug: "eat-quantization-eviction-maskste-2026-12-07"
kind: "paper"
date: "2026-12-07"
summary: "从量化误差引起的保留掩码漂移出发，完整手算 QK 误差分解、Softmax 雅可比矩阵与 Top-k 稳定条件，进一步理解 EAT 的淘汰感知训练、GQA 掩码、MaskSTE 梯度传播及动态淘汰预算。"
tags: ["边缘计算", "LLM 推理", "EAT", "KV Cache", "量化感知训练", "Top-k", "GQA", "MaskSTE"]
published: true
example: false
---

# EAT 精读：从量化误差到淘汰感知训练

> **学习日期：2026-12-07**  
> **论文：** *EAT: Eviction-Aware Training for Long-Context LLM Inference on Edge Devices*  
> **原文参考：** [OpenReview](https://openreview.net/forum?id=4YJpkRqrAO)

今天开始学习 EAT。它与此前的 KVzip 系列具有相似目标，即减少长上下文推理时的 KV Cache 开销，但选择了不同的切入点：量化和淘汰不能简单看作两个相互独立的压缩步骤。

作者关注的是，低比特量化除了改变数值，还可能改变哪些历史 KV 被保留。因此，EAT 在量化感知微调时同时模拟实际部署中的 KV 淘汰，让模型适应低精度计算与历史信息缺失共同作用的环境。

本文保留当天四个创新点的学习过程。所有手算中的向量、分数和简化模型都是教学假设；不将其作为论文实测数据或本人 GPU 实验结果。

## 一、背景：PTQ、QAT 和 EAT 有什么区别？

| 方法 | 含义 |
| --- | --- |
| PTQ（Post-Training Quantization） | 在已训练模型上进行量化或校准，不以完整量化感知微调为前提 |
| QAT（Quantization-Aware Training） | 训练前向模拟低精度误差，通过反向传播优化可训练参数 |
| EAT（Eviction-Aware Training） | 在 QAT 基础上模拟 KV 淘汰，使模型适应量化和稀疏缓存共同存在的部署环境 |

本篇主要配置为 W4A16 + KV-INT8，即 4 bit 权重、16 bit 激活、8 bit KV Cache。伪量化用于模拟部署时的数值误差，并保留能够进行梯度优化的训练参数。Query 特征可能因权重量化及前面网络层传播的误差而变化，这不等于将 Query 本身直接存储成 INT8。

## 二、创新一：量化误差如何改变 KV 淘汰结果？

### 2.1 从 Key 量化到 Top-k 翻转

教学例子：设 Query 为 $q=[1,1]$，每头维度 $d=2$，有四个历史 Key。固定 Q、V，单独模拟 Key 量化，使用 scale=0.1 的四舍五入量化，不考虑饱和：

$$
\tilde k=0.1\operatorname{round}(k/0.1),\qquad S_j=\frac{qk_j^T}{\sqrt2}
$$

| Token | 原始 Key | 量化后 Key | 原始 logit | 量化后 logit |
| --- | --- | --- | ---: | ---: |
| A | [0.90, 0.80] | [0.90, 0.80] | 1.2021 | 1.2021 |
| B | [0.24, 0.24] | [0.20, 0.20] | 0.3394 | 0.2828 |
| C | [0.26, 0.16] | [0.30, 0.20] | 0.2970 | 0.3536 |
| D | [-0.20, 0.10] | [-0.20, 0.10] | -0.0707 | -0.0707 |

例如 B 的点积由 $0.48/\sqrt2$ 降为 $0.40/\sqrt2$，C 的点积由 $0.42/\sqrt2$ 升为 $0.50/\sqrt2$。逐行 Softmax 后：

| Token | FP 注意力 | 量化注意力 | FP 保留 | 量化保留 |
| --- | ---: | ---: | --- | --- |
| A | 0.47470 | 0.47463 | 是 | 是 |
| B | 0.20034 | 0.18929 | 是 | 否 |
| C | 0.19202 | 0.20316 | 否 | 是 |
| D | 0.13294 | 0.13292 | 否 | 否 |

假设仅保留两个 KV，并直接使用该单行注意力作为教学评分（不是完整 RKV 或 SnapKV）：

$$
S_{\mathrm{FP}}=\{A,B\},\qquad S_{\mathrm{quant}}=\{A,C\}
$$

**Retention-mask Drift（保留掩码漂移）** 指同一淘汰算法在相同预算下，因为量化等数值路径差异而产生不同保留集合。这里的 B、C 交换是一个明确的数值例子，并不表示所有量化扰动都会造成翻转。

### 2.2 Q、K 同时存在误差时：Logit 的三项分解

进一步假设：

$$
q=[1,1,0,0],\quad k_1=[2,0,0,0],\quad
k_2=[0,1.8,0,0],\quad k_3=[0.2,0.2,0,0]
$$

因 $d=4$，有 $\sqrt d=2$。原始点积：

$$
S_1=\frac{2}{2}=1,\quad S_2=\frac{1.8}{2}=0.9,\quad
S_3=\frac{0.4}{2}=0.2
$$

$$
S=[1,0.9,0.2]
$$

Softmax 分母为 $e^1+e^{0.9}+e^{0.2}\approx6.3993$，因此：

$$
A=\operatorname{softmax}(S)\approx[0.42478,0.38436,0.19087]
$$

设量化误差为：

$$
\begin{aligned}
\Delta q&=[-0.1,0.1,0,0],\\
\Delta k_1&=[-0.1,0,0,0],\\
\Delta k_2&=[0,0.2,0,0],\\
\Delta k_3&=[0,0,0,0].
\end{aligned}
$$

| 向量 | 量化前 | 量化后 |
| --- | --- | --- |
| Query | [1,1,0,0] | [0.9,1.1,0,0] |
| Key1 | [2,0,0,0] | [1.9,0,0,0] |
| Key2 | [0,1.8,0,0] | [0,2.0,0,0] |
| Key3 | [0.2,0.2,0,0] | [0.2,0.2,0,0] |

根据原文的误差分析，$\tilde q_i=q_i+\Delta q_i$，$\tilde k_j=k_j+\Delta k_j$。直接展开内积得到：

$$
\begin{aligned}
\tilde S_{ij}-S_{ij}
&=\frac{(q_i+\Delta q_i)(k_j+\Delta k_j)^T-q_ik_j^T}{\sqrt d}\\
&=\frac{q_i\Delta k_j^T+\Delta q_i k_j^T+\Delta q_i\Delta k_j^T}{\sqrt d}.
\end{aligned}
$$

以 Key1 为例：

$$
\begin{aligned}
q\Delta k_1^T&=1\times(-0.1)=-0.1,\\
\Delta q k_1^T&=(-0.1)\times2=-0.2,\\
\Delta q\Delta k_1^T&=(-0.1)\times(-0.1)=0.01.
\end{aligned}
$$

因此：

$$
\Delta S_1=\frac{-0.1-0.2+0.01}{2}=-0.145,\qquad
\tilde S_1=1-0.145=0.855
$$

直接用量化后的 Q、K 验证：$0.9\times1.9/2=0.855$，与误差分解完全一致。第三项是 Q、K 扰动的交叉项，不能在任意低精度条件下直接忽略。

| 误差项（除以 $\sqrt d$ 之前） | Key1 | Key2 | Key3 |
| --- | ---: | ---: | ---: |
| $q\Delta k_j^T$ | -0.10 | 0.20 | 0 |
| $\Delta q k_j^T$ | -0.20 | 0.18 | 0 |
| $\Delta q\Delta k_j^T$ | 0.01 | 0.02 | 0 |
| $\Delta S_j$（已除以 2） | -0.145 | 0.200 | 0 |
| $\tilde S_j$ | 0.855 | 1.100 | 0.200 |

最终 $\Delta S=[-0.145,0.2,0]$，$\tilde S=[0.855,1.1,0.2]$。重新 Softmax：

$$
\tilde A=\frac{[e^{0.855},e^{1.1},e^{0.2}]}{e^{0.855}+e^{1.1}+e^{0.2}}
\approx[0.35752,0.45677,0.18571]
$$

| Key | 原始概率 | 量化概率 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| Key1 | 0.42478 | 0.35752 | -6.73 |
| Key2 | 0.38436 | 0.45677 | +7.24 |
| Key3 | 0.19087 | 0.18571 | -0.52 |

Key3 的 Logit 完全没有变化，其注意力概率却下降。这是 Softmax 分母随其他位置改变产生的耦合效应。

### 2.3 Softmax 的雅可比矩阵与一阶展开

对于 $a_j=e^{S_j}/\sum_t e^{S_t}$，对任意输入 Logit $S_t$ 求偏导：

$$
\frac{\partial a_j}{\partial S_t}
=a_j(\mathbf1_{j=t}-a_t)
$$

对角线为 $a_j(1-a_j)$，非对角线为 $-a_ja_t$。因此，其他 Key 的 Logit 增大也会使当前概率下降。

雅可比矩阵 $J$ 的第 $j$ 行、第 $t$ 列表示第 $t$ 个 Logit 对第 $j$ 个注意力概率的局部影响。代入原始注意力 $A$：

$$
\begin{aligned}
J_{11}&=0.42478(1-0.42478)\approx0.24434,\\
J_{12}&=-0.42478\times0.38436\approx-0.16327,\\
J_{13}&=-0.42478\times0.19087\approx-0.08108.
\end{aligned}
$$

完整矩阵为：

$$
J\approx\begin{bmatrix}
0.24434&-0.16327&-0.08108\\
-0.16327&0.23663&-0.07336\\
-0.08108&-0.07336&0.15444
\end{bmatrix}
$$

使用一阶泰勒展开 $\Delta A\approx J\Delta S$：

$$
\begin{aligned}
\Delta a_1&\approx0.24434(-0.145)-0.16327(0.2)=-0.06808,\\
\Delta a_2&\approx-0.16327(-0.145)+0.23663(0.2)=0.07100,\\
\Delta a_3&\approx-0.08108(-0.145)-0.07336(0.2)=-0.00292.
\end{aligned}
$$

$$
\tilde A\approx A+J\Delta S=[0.35670,0.45535,0.18795]
$$

| Key | 直接 Softmax | 一阶近似 |
| --- | ---: | ---: |
| Key1 | 0.35752 | 0.35670 |
| Key2 | 0.45677 | 0.45535 |
| Key3 | 0.18571 | 0.18795 |

两者接近而非完全相同。一阶近似忽略了 Softmax 的高阶项；这里的作用是解释局部误差传播，不需要在实际推理时显式计算雅可比矩阵。

## 三、什么情况下 Top-k 保留集合一定不变？

设原始评分从高到低排序为 $s_{(1)}\ge\cdots\ge s_{(n)}$，保留前 $K$ 个 KV。边界间隔定义为：

$$
\gamma=s_{(K)}-s_{(K+1)}
$$

最大评分扰动定义为：

$$
\epsilon=\|\tilde s-s\|_\infty=\max_i|\tilde s_i-s_i|
$$

当 $\epsilon<\gamma/2$ 时，原始 Top-k 保留集合一定不变。对于任意原来被保留的 $i$ 与被淘汰的 $j$，原始差距满足 $s_i-s_j\ge\gamma$。最坏情况下前者减少 $\epsilon$、后者增加 $\epsilon$：

$$
\tilde s_i-\tilde s_j\ge(s_i-\epsilon)-(s_j+\epsilon)
\ge\gamma-2\epsilon>0
$$

除以 2 的原因正是边界两侧可能同时向对方靠近。条件是充分而非必要的；超过阈值只意味着无法保证，不代表必然发生交换。等于阈值时可能产生并列，需考虑 tie-breaking。

回到第 2.1 节的 B、C 例子：

$$
\gamma=0.20034-0.19202=0.00832,\qquad \gamma/2=0.00416
$$

$$
\epsilon\approx\max(0.00007,0.01105,0.01114,0.00002)=0.01114
$$

因为 $0.01114>0.00416$，稳定性无法保证；观察实际数值，B 与 C 确实发生交换。

这提示我，量化与缓存淘汰的联合研究不能只比较平均量化误差，还需要关注重要性评分的选择边界：相同的数值误差，在间隔很小的 Head 中可能造成更严重的淘汰决策变化。

## 四、创新二：EAT 的训练目标与逐层前向过程

传统 dense QAT 在完整 Prompt 缓存下优化语言模型损失：

$$
R_{\mathrm{dense}}(\theta)=\mathbb E_{(x,y)}[-\log p_\theta^{\mathrm{quant}}(y\mid x)]
$$

EAT 将淘汰比例引入训练：

$$
\mathcal L_{\mathrm{EAT}}(\theta)=\mathbb E_{(x,y),r\sim\mathcal D_r}
[-\log p_\theta^{\mathrm{quant+evict}}(y\mid x;r)]
$$

其中 $\theta$ 为需要优化的 backbone 参数，$x,y$ 是 Prompt 与监督答案，$r$ 表示淘汰比例而非保留比例。对于多 Token 答案，负对数似然由各答案位置的条件概率累加得到。EAT 优化的是最终答案预测，而不是 Fast KVzip 中教师 KV 分数的 BCE 蒸馏损失。

### 4.1 教学训练样本与量化注意力

Prompt：“日本的首都是哪里？”；正确 Response：“东京”。将 Prompt 简化为 $[A,B,C,D]$，分别表示“日本、的、首都、哪里”。取 $r=0.5$，从四个候选 Prompt KV 中保留两个。

假设伪量化后 Q、K、V 分别为 $\tilde Q,\tilde K,\tilde V$：

$$
\tilde S=\frac{\tilde Q\tilde K^T}{\sqrt d},\qquad
\tilde A=\operatorname{softmax}(\tilde S+M_{\mathrm{causal}})
$$

教学注意力矩阵为：

$$
\tilde A=\begin{bmatrix}
1&0&0&0\\
0.6&0.4&0&0\\
0.5&0.1&0.4&0\\
0.4&0.1&0.3&0.2
\end{bmatrix}
$$

第一行只有 A 对应的概率非零，第二行只有 A、B 可访问，是因果掩码的结果：每个位置只允许访问自身和此前 Token。它与 EAT 后续的淘汰掩码不同。

取最后两个 Query 作为教学观察窗口：

$$
\tilde A_{\mathrm{obs}}=\begin{bmatrix}0.5&0.1&0.4&0\\0.4&0.1&0.3&0.2\end{bmatrix}
$$

沿 Query 维度取平均，得到简化的重要性评分：

$$
\begin{aligned}
s_A&=(0.5+0.4)/2=0.45,\\
s_B&=(0.1+0.1)/2=0.10,\\
s_C&=(0.4+0.3)/2=0.35,\\
s_D&=(0+0.2)/2=0.10.
\end{aligned}
$$

保留 A、C，淘汰 B、D。这里简化了完整 SnapKV/RKV 的窗口保护、池化等实现细节，仅展示量化评分到淘汰掩码的转换。

### 4.2 为什么淘汰后需要重新 Softmax？

前向淘汰掩码定义为：

$$
(M_E)_j=\begin{cases}-\infty,&j\in E_{\mathrm{evict}}\\0,&\text{其他位置}\end{cases}
$$

因此 $M_E=[0,-\infty,0,-\infty]$。选择最后一个 Prompt Query 的教学计算行，假设它能访问四个 Prompt Key：

$$
\tilde S_D=[\ln4,\ln1,\ln3,\ln2],\qquad
\tilde V=[1,-1,2,-2]^T
$$

不进行淘汰时：

$$
\tilde A_D=[0.4,0.1,0.3,0.2]
$$

$$
O_{\mathrm{QAT}}=0.4\times1-0.1+0.3\times2-0.2\times2=0.5
$$

添加掩码后：

$$
L_D=[\ln4,-\infty,\ln3,-\infty]
$$

重新 Softmax，利用 $e^{-\infty}=0$：

$$
A_{\mathrm{EAT}}=[4/7,0,3/7,0]
$$

$$
O_{\mathrm{EAT}}=\frac47\times1+\frac37\times2=\frac{10}{7}\approx1.42857
$$

仅在 Softmax 后把 B、D 概率置零而不重新归一化，剩余概率总和就不是 1，与物理删除 KV 的注意力计算不同。列掩码在给定相同 Q、K、V 的局部注意力计算中能够模拟删除效果，但不等价于训练时真实释放内存，也不保证整个多层网络与先完整 Prefill 后压缩的隐藏状态一致。

### 4.3 从 Attention 输出到语言模型损失

假设输出空间简化为“东京”和“大阪”两个候选，正确答案对应 Logit 为 $O$，另一个为 0，则正确答案概率为：

$$
p=\frac{e^O}{e^O+1},\qquad \mathcal L=-\ln p
$$

| 方法 | Attention 输出 | 正确答案概率 | 交叉熵损失 |
| --- | ---: | ---: | ---: |
| QAT（完整量化缓存） | 0.5 | 0.62246 | 0.47408 |
| EAT（模拟淘汰） | 1.42857 | 0.80668 | 0.21483 |

本教学案例中，删掉 B、D 恰好提高正确答案概率，但不能推广为淘汰总能提高准确率。训练目标的关键在于，让模型在受到实际信息缺失约束时，仍然通过任务损失优化参数。

## 五、GQA 掩码：一个 KV Head 的淘汰如何广播？

假设 4 个 Query Head、2 个 KV Head，分组大小 $G=2$。Q1、Q2 共享 KV1；Q3、Q4 共享 KV2。Prompt 为 A、B、C、D，Response 为 R。假设不同 KV Head 淘汰集合为：

$$
E^{(1)}=\{B,D\},\qquad E^{(2)}=\{A,C\}
$$

同一个 Token 可以在不同 KV Head 中有不同保留状态。共享同一个 KV Head 的 Query Head 必须遵守相同的列淘汰掩码。

| Query Head | A | B | C | D | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 → KV1 | 0 | $-\infty$ | 0 | $-\infty$ | 0 |
| Q2 → KV1 | 0 | $-\infty$ | 0 | $-\infty$ | 0 |
| Q3 → KV2 | $-\infty$ | 0 | $-\infty$ | 0 | 0 |
| Q4 → KV2 | $-\infty$ | 0 | $-\infty$ | 0 | 0 |

该表是 Head 维度的掩码简化表示，并不是实际的 Query-position × Key-position 注意力矩阵。若完整序列包含 5 个 Token，省略 Batch 维度，注意力张量形状为 $[4,5,5]$。掩码广播至各 Head 对应的 Query 位置并叠加因果限制：

$$
L=\tilde S+M_{\mathrm{causal}}+M_E
$$

R 不参与这里的 Prompt 淘汰，但未来 Response 位置仍会被因果掩码屏蔽。若某行所有可访问位置都被屏蔽，普通 Softmax 会出现未定义归一化，实际实现需要保留有效位置或显式处理全掩码行。

## 六、创新三：MaskSTE 与反向传播

### 6.1 Top-k 的离散性与 STE

假设 B 的评分为 0.70，是最后一个保留项。C 从 0.68 提高到 0.69，选择集合不变；当 C 超过 0.70 时，保留决策才突然跳变。硬 Top-k 掩码对分数的映射几乎处处梯度为零，不能像线性层那样学习选择边界。

STE（Straight-Through Estimator）常用于量化训练。以 $y=\operatorname{round}(x)$ 为例，$x=1.3$ 时前向输出 $y=1$，反向则可以采用替代导数 $\partial y/\partial x\approx1$。EAT 的 MaskSTE 是另一种带梯度掩码的操作；它不是把硬 Top-k 本身变为可微选择器。

原文的操作可写为：

$$
\operatorname{MaskSTE}(L,M_{\mathrm{grad}})=\begin{cases}
L,&\text{forward}\\
\nabla_L\odot M_{\mathrm{grad}},&\text{backward}
\end{cases}
$$

前向返回输入，反向将上游 Logit 梯度与二值掩码逐元素相乘：保留位置为 1，淘汰位置为 0。

### 6.2 完整梯度手算

为了与前一个案例区分，使用原学习记录中的另一组教学数据，暂时只看一个能访问全部四个候选 Prompt Key 的 Query（不计 Response Key）：

$$
\tilde S=[\ln4,\ln3,\ln2,0],\quad \tilde V=[1,10,4,-2]^T
$$

保留 A、C，淘汰 B、D：

$$
L=[\ln4,-\infty,\ln2,-\infty],\qquad
A=[2/3,0,1/3,0]
$$

$$
O=\frac23\times1+\frac13\times4=2
$$

假设正确答案的输出 Logit 为 $O$，错误候选为 0，则：

$$
p=\frac{e^2}{e^2+1}\approx0.880797,\qquad
\mathcal L=-\ln p\approx0.126928
$$

由 Softmax 与交叉熵求导：

$$
\frac{\partial\mathcal L}{\partial O}=p-1\approx-0.119203
$$

由于 $O=\sum_j a_jv_j$，利用 Softmax 雅可比矩阵：

$$
\frac{\partial O}{\partial L_j}=a_j(v_j-O)
$$

链式法则给出：

$$
\frac{\partial\mathcal L}{\partial L_j}=(p-1)a_j(v_j-O)
$$

分别代入四个位置：

$$
\begin{aligned}
g_A&=(-0.119203)(2/3)(1-2)\approx0.07947,\\
g_B&=(-0.119203)(0)(10-2)=0,\\
g_C&=(-0.119203)(1/3)(4-2)\approx-0.07947,\\
g_D&=(-0.119203)(0)(-2-2)=0.
\end{aligned}
$$

反向掩码为 $M_{\mathrm{grad}}=[1,0,1,0]$：

$$
\boxed{\nabla_L^{\mathrm{masked}}=[0.07947,0,-0.07947,0]\odot[1,0,1,0]
=[0.07947,0,-0.07947,0]}
$$

这些梯度可以继续传递给 Q、K 投影及相关模型参数；被淘汰列的直接梯度为零，不意味着该 Token 在所有 Query、层、残差或其他计算路径中的全部梯度都消失。

### 6.3 一个需要进一步核实的问题

值得注意的是，在本例的严格 $-\infty$ 掩码与标准 Softmax 计算下，B、D 的直接 Logit 梯度在应用 MaskSTE 之前已为零。因此，仅凭上述公式无法证明额外乘一次掩码就会改变这一条梯度路径。

原文报告了 MaskSTE 的消融收益，但为什么无 MaskSTE 的具体实现存在额外的梯度影响，仍需核对完整训练计算图。当前未进行代码复现，不能把作者的设计意图直接等同于已证明的独立梯度收益。这是后续学习中值得保留的一个问题。

## 七、创新四：动态淘汰比例训练

作者没有固定一个淘汰比例，而是在训练中随机采样：

$$
r\sim U(0.5,0.9)
$$

其期望为 $\mathbb E[r]=(0.5+0.9)/2=0.7$。这表示平均淘汰比例为 70%，而不是每个样本都只保留 70% 的缓存。

训练目标再次写为：

$$
\mathcal L_{\mathrm{EAT}}(\theta)=\mathbb E_{(x,y),r\sim\mathcal D_r}[-\log p_\theta^{\mathrm{quant+evict}}(y\mid x;r)]
$$

例如三个不同淘汰比例的教学样本，假设正确答案预测概率分别为 0.80、0.65、0.50：

| 淘汰比例 | 正确答案概率 | 交叉熵 |
| --- | ---: | ---: |
| 50% | 0.80 | 0.22314 |
| 70% | 0.65 | 0.43078 |
| 90% | 0.50 | 0.69315 |

若将它们等权组成简化训练批次，平均损失为：

$$
\bar{\mathcal L}=\frac{0.22314+0.43078+0.69315}{3}\approx0.44902
$$

计算平均梯度后更新同一个模型：

$$
\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\eta\frac{g_{50}+g_{70}+g_{90}}{3}
$$

它不是训练三个独立模型，而是让同一组参数适应多个缓存预算。每个序列采样的淘汰比例与各层实际计算出的淘汰集合是两个概念：比例可以相同，而不同层、不同 Head 的保留位置仍可能不同。

## 八、四个创新点之间的联系

```text
量化误差 → 评分边界扰动 → 可能出现保留掩码漂移
                        ↓
训练中同时引入伪量化与固定策略的 KV 淘汰
                        ↓
按 GQA 分组广播列掩码，重新计算稀疏 Attention
                        ↓
预测答案并计算语言模型交叉熵，使用 MaskSTE 反向传播
                        ↓
随机采样淘汰比例，优化同一个 backbone
```

EAT 没有提出全新的 KV 重要性评分算法，也不直接要求量化前后的保留集合完全一致。它优化的是模型在量化与淘汰共同约束下的最终任务表现。

| 对比维度 | Fast KVzip | EAT |
| --- | --- | --- |
| 研究重点 | 降低重要性评分的在线成本 | 降低量化与淘汰同时使用时的性能损失 |
| 训练对象 | 新增 Gate，冻结原始模型 | 优化原始 backbone |
| 监督信号 | KVzip 重建教师评分 | 正确答案 Token |
| 损失 | BCE 蒸馏 | 语言模型负对数似然 |

## 九、今天的理解与下一步

今天最关键的认识是：**数值精度变化不仅会影响注意力输出，还可能改变模型能访问哪些历史信息。** 因而量化误差与淘汰产生的结构变化应当联合考虑。

后续值得继续研究的方向是选择边界间隔能否帮助制定混合精度或缓存预算策略，以及 MaskSTE 的真实梯度路径如何与实验消融对应。下一步先通过 CPU 教学程序验证评分翻转、归一化和梯度掩码，再进一步阅读原文实验部分。这些属于后续计划，并非已经完成的复现结果。

> **整理说明：** 依据 12 月 7 日原始学习记录重组，保留两组量化手算、Top-k 稳定性证明、EAT 前向案例、GQA 掩码与 MaskSTE 梯度计算。AI 用于校对数值、补全推导与 Markdown 表格。动态预算的数字例子是教学补充，不是原论文测量结果；目前未复现大模型微调或端侧部署实验。
