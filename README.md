# autodiff-bench

A check on whether PyTorch and JAX, at different precisions, agree on what a gradient says about a model.

## The question

Many claims about what happens inside a language model rest on a gradient. The gradient is treated as exact. It comes from a framework, a number format and an attention kernel, and each of those rounds differently. If a head is named as important in PyTorch and not in JAX, the claim belongs to the software as much as to the model.

## Quick start

```
git clone https://github.com/riteshroshann/autodiff-bench
cd autodiff-bench
uv sync
uv run python adbench.py demo
uv run pytest -q
```

The demo uses a tiny random model and needs no download.

## How it works

One small GPT is written twice, line for line, in PyTorch and in JAX. Both load the same weights and score every attention head with the same formula. Each runs in float64, float32 and bfloat16, with a plain attention and with the framework's own. PyTorch in float64 is the reference, and it is checked against finite differences, which use no autodiff at all.

Then the question is how often the ten most important heads change, compared with how often one system disagrees with itself.

## Status

The code and 24 tests run. No results yet: no attribution on a real model has been compared.

One thing turned up while testing. JAX's built-in attention computes its softmax in float32 even when everything else is float64, so its float64 gradients were right to about 1e-7 and not 1e-15. JAX says so in a source comment.

## What would prove this wrong

If the top heads change less than 5 points more often than under a plain rerun, for every system, the claim is wrong.. PREREG.md has the rule.

## What it will not show

It runs on a CPU for now, so it says nothing about GPU kernels. Two heads that are nearly tied can swap under any noise, and the report counts that apart.

## Files

`adbench.py` has both models. `report.py` makes every number. [GradBench](https://github.com/gradbench/gradbench) and Microsoft's [ADBench](https://github.com/microsoft/ADBench) compare autodiff tools for speed. This repo is not related to them.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
