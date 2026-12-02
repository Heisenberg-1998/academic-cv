---
title: "从训练损失到困惑度：语言模型究竟学会了什么？"
summary: "从预测下一个 token 出发，理解交叉熵与困惑度，以及如何在 LoRA 微调和工具调用任务中正确解读这些指标。"
date: 2026-12-01
draft: false
math: true
authors:
  - me
categories:
  - Technical Notes
tags:
  - LLMs
  - Perplexity
  - Supervised Fine-Tuning
  - LoRA
  - Model Evaluation
image:
  focal_point: Center
  caption: "困惑度是平均负对数似然的指数；它的含义取决于评分对象和平均方式。"
build:
  list: never
---

进行 LoRA 微调时，训练日志会反复输出一个叫作 **loss（损失）** 的数值。在我最近的一次训练中，第一轮的日志 loss 从约 2.09 降到了约 0.65，中间也出现了一些波动。我们很容易把它理解成“模型回答工程问题的能力提高了”。但这个数字究竟说明了什么？

{{< language-switch href="/blog/understanding-llm-perplexity/" label="English" >}}

对于通常的下一个 token 预测目标，loss 降低，意味着在所评估的上下文与平均规则下，模型给参考 token 分配的概率提高了。**困惑度（Perplexity，简称 PPL）**用另一种数值尺度表达这种预测不确定性。它不能直接衡量事实正确性、工具调用成功率或工程可靠性。

本文从概率出发，逐步解释 loss 与困惑度的关系，再结合只监督 assistant 输出的 SFT 训练，说明这些数字应该如何阅读。

## 1. 预测下一个 token，就是给候选内容分配概率

假设我们给模型一个句子的开头：

> 火灾后，应检查混凝土是否出现……

语言模型会给词表中的各个 token 分配概率。为了便于理解，假设不同后续内容获得了下面的概率：

| 后续内容 | 概率 |
|---|---:|
| 裂缝 | 0.60 |
| 剥落 | 0.25 |
| 变色 | 0.10 |
| 其余选项合计 | 0.05 |

这是一个教学示例，不是 Qwen 的实测输出。表中将每个词语视作一个候选结果；实际 tokenizer 可能把一个词拆成多个 token。

如果参考文本接下来写的是“裂缝”，模型分配给它的概率就是 0.60。如果另一个模型只给“裂缝”分配了 0.01，那么当参考文本揭晓时，第二个模型就会更加“意外”。

这里可能存在多种合理的后续表达。但基于参考文本的评分，评价的是数据中实际出现的那种表达的概率。因此，两种答案即使都正确，也不一定获得相同的评分。

## 2. 从概率到交叉熵损失

设 $x_t$ 是位置 $t$ 上的参考 token，$x_{\lt t}$ 是它之前的上下文。模型给这个 token 分配的概率为

{{< math >}}
$$
p_t=p_\theta(x_t\mid x_{\lt t}).
$$
{{< /math >}}

这个 token 的负对数似然是 $-\ln p_t$。概率接近 1，惩罚就很小；概率接近 0，惩罚就很大。对 $N$ 个参与评分的 token 取平均，得到

{{< math >}}
$$
L_{\mathrm{token}}=-\frac{1}{N}\sum_{t=1}^{N}\ln p_\theta(x_t\mid x_{\lt t}).
$$
{{< /math >}}

当目标标签是确定的参考 token 时，这就是常见的交叉熵损失。对数还可以把序列条件概率的连乘转换为求和，让计算更方便，也更容易避免数值问题。

![参考 token 的概率与损失，以及平均损失与困惑度的关系](loss-and-perplexity.png)

*图 1. 左图：模型给参考 token 的概率越低，惩罚越大。右图：困惑度随平均负对数似然而指数增长。两张图都是数学示意，不是训练实验结果。图内采用英文标注，便于与英文版对照。*

## 3. 困惑度就是平均损失的指数

当损失使用自然对数时，困惑度为

{{< math >}}
$$
\mathrm{PPL}=\exp(L_{\mathrm{token}})
=\left(\prod_{t=1}^{N}\frac{1}{p_t}\right)^{1/N}.
$$
{{< /math >}}

也就是说，困惑度是模型给参考 token 分配的概率之倒数的几何平均值。

| 平均 token 损失 | 困惑度 |
|---:|---:|
| 0.0 | 1.00 |
| 0.5 | 1.65 |
| 1.0 | 2.72 |
| 2.0 | 7.39 |
| 3.0 | 20.09 |

对于这个标准的似然定义，困惑度的理论下限是 1。在**相同的评估设置下**，越低表示对参考文本的预测越好。如果损失使用的是以 2 为底的对数，则对应公式为 $2^L$。

### 困惑度为 10，就是有 10 个候选词吗？

如果模型在每个评分位置都给实际出现的 token 分配 0.1 的概率，那么困惑度就是 10。这启发了一种直观解释：它相当于在若干个等概率选项之间进行选择，困惑度表示这个“等效选项数”。

但这不意味着模型真的只考虑了 10 个词，也不意味着准确率为 10%。真实概率分布并不均匀，而且困惑度关心的是分配给参考 token 的概率，不只是概率最高的候选是否恰好正确。

## 4. 一个可以自己计算的例子

假设模型给三个参考 token 分配的概率分别为 0.8、0.5 和 0.25，则

{{< math >}}
$$
L=-\frac{\ln 0.8+\ln 0.5+\ln 0.25}{3}\approx0.7675,
\qquad \mathrm{PPL}\approx2.1544.
$$
{{< /math >}}

使用 Python 标准库就可以复现：

```python
import math

reference_probabilities = [0.8, 0.5, 0.25]
loss = -sum(math.log(p) for p in reference_probabilities) / len(reference_probabilities)
perplexity = math.exp(loss)

print(f"Mean token loss: {loss:.4f}")  # 0.7675
print(f"Perplexity: {perplexity:.4f}")  # 2.1544
```

注意，这里并不是对三个概率的倒数直接求算术平均，而是先对负对数概率求平均，再取指数。

## 5. 为什么 SFT 日志中的 loss 需要仔细看？

进行监督微调时，我们可以只监督 assistant 的输出。用户消息、系统指令、工具返回都可以作为模型的输入上下文，但不参与损失计算。根据训练格式，assistant 的监督目标还可能包含工具名称、调用参数和最终答案。

因此，得到的指标是有条件的：**给定当前对话和工具历史后，模型能多好地预测参考 assistant 输出？**

损失的平均方式也很重要。我目前的训练日志这样描述训练目标：

```text
Mean assistant-target token CE per turn,
averaged over sampled turns.
One pass per turn; no tool oversampling.
```

设共有 $M$ 个 assistant 训练目标，第 $j$ 个目标含 $N_j$ 个受监督 token，其平均 token 损失为 $L_j$。我们可以采用两种不同的平均方式：

{{< math >}}
$$
L_{\mathrm{turn}}=\frac{1}{M}\sum_{j=1}^{M}L_j,
\qquad
L_{\mathrm{token}}=\frac{\sum_{j=1}^{M}N_jL_j}{\sum_{j=1}^{M}N_j}.
$$
{{< /math >}}

前者让每个 assistant 目标具有相同权重，后者让每个受监督 token 具有相同权重。两种结果可能差别很大：

| 示例目标 | 受监督 token 数 | 平均 token 损失 |
|---|---:|---:|
| 短回答 | 20 | 0.5 |
| 长回答 | 200 | 1.5 |

对这两个目标，按回合平均得到 $L_{\mathrm{turn}}=1.0$，取指数后为 2.72。按 token 加权得到的平均损失约为 1.4091，对应整个语料的 token 困惑度约为 4.09。

对回合平均损失取指数，在数学上没有问题，但应该明确称为按回合加权的指标。它等于各目标困惑度的几何平均值，不能不加说明地当作通常按 token 统计的语料困惑度。

训练日志还有另一项限制：它统计的是模型参数不断更新期间的损失。更容易复现的评估方式，是固定一个模型检查点，在固定开发集上重新计算。本文开头引用的日志值只是训练过程中的观察，并不是已经完成的模型检查点对比实验。

## 6. 实际如何计算按 token 加权的困惑度？

对于因果语言模型，位置 $t$ 的 logits 用来预测位置 $t+1$ 的 token。因此，一个基本评分过程需要先对齐 logits 和标签，排除不参与监督的位置，再累积总损失和 token 数量：

```python
import math
import torch.nn.functional as F

def batch_nll_and_count(logits, labels):
    # labels must already mask padding and all unsupervised positions with -100.
    shifted_logits = logits[:, :-1, :].contiguous().float()
    shifted_labels = labels[:, 1:].contiguous()
    count = int(shifted_labels.ne(-100).sum().item())
    if count == 0:
        return 0.0, 0
    nll = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return float(nll.item()), count

# In model.eval() and torch.no_grad(), accumulate over the development set:
# total_nll += batch_nll
# total_count += batch_count
# ppl = math.exp(total_nll / total_count)  # require total_count > 0
```

这是一段评分代码，不是完整评估脚本。它假设输入的是尚未移位的因果模型 logits，并且标签掩码已正确构造。完整实现还需要规定 tokenizer、聊天模板、上下文处理方式，以及多卡场景下的汇总方法。长序列中，把全部 logits 转为 float32 可能占用很多显存，实际应用可以采用分块损失计算。

关键在于：先跨 batch 累加负对数似然和有效 token 数，再做除法。直接平均各个 batch 的困惑度，通常得不到整个语料的困惑度。

## 7. 困惑度低，不等于工程 Agent 能力强

计算困惑度时，通常采用 **teacher forcing（教师强制）**：预测每个参考 token 时，模型看到的是前面正确的参考 token。在工具调用数据中，评分后续回答时，还可能已经给模型提供了记录中的工具返回。

真实运行时，Agent 必须自己选择工具、生成参数、执行调用，再根据实际返回继续行动。前面的一次错误就可能改变后续过程。基于参考上下文的困惑度并没有测试这条完整链路。

例如，在灾后评估中，模型可能很熟练地生成某种解释，却混淆了受火高温状态下的材料性能和冷却后的残余性能。数据里反复出现的错误解释，也可能变得很容易预测。仅凭较低困惑度，无法排除这些问题。

| 评估方式 | 主要检查什么 |
|---|---|
| 开发集困惑度 | 给定上下文后，对未参与训练的参考 token 的预测能力 |
| 工具选择正确率 | 是否选择了适当工具 |
| 参数校验与数值核验 | 参数、单位和计算结果是否正确 |
| 证据审核 | 引用是否支持结论及其适用条件 |
| 自主运行的工程案例评测 | 是否完成了真实的多步骤任务 |

比较 Base 与 LoRA 时，我会固定 tokenizer、开发集、聊天模板、上下文长度、损失掩码和平均方式，再将预测损失与自主工具调用结果一起报告。开发集可以用于选择模型；独立工程测试集则应保留到最终评估时使用。

## 8. 这和 t-SNE 中的 perplexity 是同一个东西吗？

两者都与信息量取指数有关，但用途不同。

t-SNE 的 perplexity 来自邻居概率分布的熵，通常是用户预先设定的邻域尺度超参数。语言模型的困惑度来自参考 token 在模型分布下的交叉熵，是评估时测量出来的结果。

因此，t-SNE 设置 `perplexity=30`，不能拿来和语言模型的 PPL 为 30 进行比较。此前的 [t-SNE 博客](/blog/understanding-tsne-zh/)介绍了它作为邻域尺度的含义。

对于语言模型，与其只问“困惑度有多低”，更值得问的是：“它是在什么数据、什么上下文和什么评分规则下得到的？”明确这些条件，才能正确理解这个数字。

## 延伸阅读

1. [Hugging Face Transformers：Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)：困惑度定义、tokenizer 的影响与上下文窗口评估。
2. [PyTorch：CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)：损失聚合方式和忽略标签的处理。
3. [直观理解 t-SNE](/blog/understanding-tsne-zh/)：perplexity 在邻域可视化中的不同作用。
