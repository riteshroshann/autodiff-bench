# autodiff-bench

A test of whether the choice of autodiff system, number format or attention kernel can change an attribution result.

## The question

Attribution methods rank parts of a model by a gradient. Two systems given the same model and inputs do not return the same gradient to the last bit. Usually nobody checks whether the ranking survives.

The plan is to run one model in JAX and PyTorch, take float64 as the reference, and measure first the gradient error and then whether the ranking moves. The name differs from Microsoft's ADBench, which is a separate and earlier benchmark of autodiff speed.

## Status

No code yet. No results yet. The order of work is: read the closest prior work and write PRIOR.md, commit a preregistration (PREREG.md), then write code and tests. What is new here, if anything, is left open until PRIOR.md supports it.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
