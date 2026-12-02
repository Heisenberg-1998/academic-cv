---
title: "From Training Loss to Perplexity: What Does a Language Model Actually Learn?"
summary: "An intuitive guide to next-token probabilities, cross-entropy, and perplexity, with practical notes on LoRA fine-tuning and tool-calling evaluation."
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
  caption: "Perplexity is the exponential of mean negative log-likelihood; its interpretation depends on what is scored and how it is averaged."
---

During LoRA fine-tuning, the training log repeatedly reports a number called **loss**. In one of my recent runs, the logged loss fell from approximately 2.09 to 0.65 during the first epoch, with fluctuations along the way. It is tempting to read this as evidence that the model has become better at answering engineering questions. But what, exactly, has improved?

{{< language-switch href="/blog/understanding-llm-perplexity-zh/" label="中文" >}}

For the usual next-token objective, a lower loss means that the model assigns higher probability to the reference tokens under the evaluated contexts and averaging scheme. **Perplexity (PPL)** expresses this same predictive uncertainty on a different scale. It does not directly measure factual correctness, successful tool use, or engineering reliability.

This article develops the connection between probability, loss, and perplexity, then explains how to interpret these quantities in an assistant-only SFT workflow.

## 1. Predicting the next token means assigning probabilities

Consider the beginning of a sentence:

> After the fire, the concrete should be checked for …

A language model produces a probability distribution over its vocabulary for the next token. For illustration, imagine that possible continuations receive the following probabilities:

| Continuation | Probability |
|---|---:|
| cracking | 0.60 |
| spalling | 0.25 |
| discoloration | 0.10 |
| all other options combined | 0.05 |

This is a teaching example, not measured Qwen output. It treats each displayed continuation as one possible outcome; actual tokenization may split a word into several tokens.

If the reference continuation is “cracking,” the model assigned it a probability of 0.60. If another model assigned it only 0.01, that second model would be much more surprised by the observed continuation.

There may be several reasonable continuations. A reference-based score nevertheless evaluates the probability of the continuation that actually appears in the dataset. This distinction matters when two differently worded answers are both correct.

## 2. From probability to cross-entropy loss

Let $x_t$ be the reference token at position $t$, and let $x_{\lt t}$ denote the preceding context. The model assigns the probability

{{< math >}}
$$
p_t=p_\theta(x_t\mid x_{\lt t}).
$$
{{< /math >}}

The negative log-likelihood of that token is $-\ln p_t$. A probability close to one gives a small penalty; a probability close to zero gives a large penalty. Averaging over $N$ scored tokens gives

{{< math >}}
$$
L_{\mathrm{token}}=-\frac{1}{N}\sum_{t=1}^{N}\ln p_\theta(x_t\mid x_{\lt t}).
$$
{{< /math >}}

For hard reference-token labels, this is the familiar cross-entropy objective. The logarithm also turns a product of conditional sequence probabilities into a sum, making the calculation convenient and numerically manageable.

![Token penalty and the exponential relationship between loss and perplexity](loss-and-perplexity.png)

*Figure 1. Left: the penalty assigned to a reference token rises as its predicted probability falls. Right: perplexity grows exponentially with mean negative log-likelihood. Both curves are mathematical illustrations, not training results.*

## 3. Perplexity is the exponential of mean loss

With natural logarithms, perplexity is

{{< math >}}
$$
\mathrm{PPL}=\exp(L_{\mathrm{token}})
=\left(\prod_{t=1}^{N}\frac{1}{p_t}\right)^{1/N}.
$$
{{< /math >}}

It is the geometric mean of the inverse probabilities assigned to the reference tokens.

| Mean token loss | Perplexity |
|---:|---:|
| 0.0 | 1.00 |
| 0.5 | 1.65 |
| 1.0 | 2.72 |
| 2.0 | 7.39 |
| 3.0 | 20.09 |

For this standard likelihood-based definition, the theoretical minimum is one. Lower is better **for prediction on the same evaluation setup**. If the loss is measured with base-two logarithms instead, the corresponding expression is $2^L$.

### Does a perplexity of ten mean ten possible words?

If the model assigns the observed token a probability of 0.1 at every scored position, its perplexity is ten. This motivates the interpretation of an *effective number of equally likely choices*.

It does not mean that the model literally considers only ten words. Nor does it imply ten-percent accuracy. Real distributions are uneven, and perplexity depends on probabilities rather than just whether the highest-ranked token matches the reference.

## 4. A small example we can calculate ourselves

Suppose the probabilities assigned to three reference tokens are 0.8, 0.5, and 0.25. Then

{{< math >}}
$$
L=-\frac{\ln 0.8+\ln 0.5+\ln 0.25}{3}\approx0.7675,
\qquad \mathrm{PPL}\approx2.1544.
$$
{{< /math >}}

The calculation can be reproduced with standard Python:

```python
import math

reference_probabilities = [0.8, 0.5, 0.25]
loss = -sum(math.log(p) for p in reference_probabilities) / len(reference_probabilities)
perplexity = math.exp(loss)

print(f"Mean token loss: {loss:.4f}")  # 0.7675
print(f"Perplexity: {perplexity:.4f}")  # 2.1544
```

Notice that this does not average the three inverse probabilities arithmetically. It averages their logarithms before exponentiating.

## 5. Why an SFT training loss needs a closer look

In supervised fine-tuning, we may supervise only the assistant's output. User messages, system instructions, and tool results can be provided as context while being excluded from the loss. Tool names, arguments, and final answers may all be included among the assistant targets, depending on the training format.

The resulting quantity is therefore conditional: how well does the model predict the reference assistant output **given the supplied conversation and tool history**?

The averaging rule matters too. My current training log describes the objective as:

```text
Mean assistant-target token CE per turn,
averaged over sampled turns.
One pass per turn; no tool oversampling.
```

For $M$ assistant targets, let $N_j$ be the number of supervised tokens in target $j$, and let $L_j$ be its mean token loss. Two possible aggregate losses are

{{< math >}}
$$
L_{\mathrm{turn}}=\frac{1}{M}\sum_{j=1}^{M}L_j,
\qquad
L_{\mathrm{token}}=\frac{\sum_{j=1}^{M}N_jL_j}{\sum_{j=1}^{M}N_j}.
$$
{{< /math >}}

The first gives equal weight to each assistant target. The second gives equal weight to each supervised token. They can differ considerably:

| Illustrative target | Supervised tokens | Mean token loss |
|---|---:|---:|
| Short answer | 20 | 0.5 |
| Long answer | 200 | 1.5 |

For these two targets, $L_{\mathrm{turn}}=1.0$ and $\exp(L_{\mathrm{turn}})=2.72$. The token-weighted loss is approximately 1.4091, giving a corpus token perplexity of approximately 4.09.

Exponentiating the turn-averaged loss is mathematically valid, but the result should be labeled as a turn-weighted measure. It is the geometric mean of the target-level perplexities, not the usual token-weighted corpus perplexity.

A running training loss has another limitation: it aggregates observations made while the model is being updated. A more reproducible evaluation freezes a checkpoint and evaluates it on a fixed development set. The logged training values at the beginning of this article are observations from a run, not a completed checkpoint comparison.

## 6. Computing token-weighted perplexity in practice

For a causal language model, logits at position $t$ predict the token at position $t+1$. A minimal scoring calculation therefore shifts logits and labels, excludes masked labels, and accumulates the total loss and token count:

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

This is a scoring fragment, not a complete evaluation script. It assumes unshifted causal-model logits and correctly constructed labels. A full implementation must also define the tokenizer, chat template, context handling, and any distributed aggregation. A float32 copy of all logits can be expensive for long sequences; production evaluation may need chunked loss computation.

The essential point is to sum negative log-likelihood and scored-token counts across batches before dividing. Averaging batch perplexities directly does not generally produce corpus perplexity.

## 7. Low perplexity does not prove a capable engineering Agent

Perplexity evaluation commonly uses **teacher forcing**: each reference token is predicted using the correct preceding reference tokens. In a tool-calling dataset, a later answer may also be scored with the recorded tool response already supplied.

An autonomous Agent must generate its own tool choice and arguments, execute the tool, and respond to what actually comes back. An early mistake can change the rest of the trajectory. Reference-conditioned perplexity does not test this complete process.

For post-fire assessment, a model might predict a familiar explanation fluently while confusing material properties during heating with residual properties after cooling. A frequent but incorrect explanation can also become easy to predict. Lower perplexity alone does not rule out either problem.

| Evaluation | What it examines |
|---|---|
| Development-set perplexity | Prediction of held-out reference tokens under specified context |
| Tool-selection accuracy | Choice of an appropriate tool |
| Argument validation and numerical checks | Parameters, units, and computational results |
| Evidence review | Whether cited sources support the conclusion and applicability |
| Autonomous case evaluation | Completion of the actual multi-step task |

For a Base-versus-LoRA comparison, I would hold the tokenizer, development examples, chat template, context length, loss mask, and averaging rule fixed. I would report predictive loss alongside autonomous tool-use results. Development cases can guide model selection; a separate engineering test set should remain reserved for final evaluation.

## 8. Is this the same perplexity used in t-SNE?

Both uses are connected to exponentiated information measures, but they play different roles.

In t-SNE, perplexity is derived from the entropy of a neighbor-probability distribution. It is usually selected by the user as a neighborhood-scale hyperparameter. In language-model evaluation, perplexity comes from the cross-entropy of reference tokens under the model and is measured as an evaluation result.

Consequently, a t-SNE setting of `perplexity=30` cannot be compared with a language-model PPL of 30. The earlier [t-SNE article](/blog/understanding-tsne/) describes the neighborhood interpretation.

For language models, the most useful question is not simply “How low is the perplexity?” It is “On which data, under which conditioning and scoring rules, did the model achieve that value?” Those details make the number interpretable.

## Further reading

1. [Hugging Face Transformers: Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity) — the definition, tokenizer dependence, and context-window evaluation.
2. [PyTorch: CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) — loss reduction and ignored targets.
3. [Understanding t-SNE](/blog/understanding-tsne/) — the different role of perplexity in neighborhood visualization.
