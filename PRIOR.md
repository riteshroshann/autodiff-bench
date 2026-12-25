# Prior work

Searched on 2026-12-25: arXiv (autodiff with precision, correctness or benchmark; floating point with interpretability; JAX with PyTorch; attention kernels), OpenReview, Semantic Scholar. "Part read" means the opening and the sections named.

## The closest work

**Fuzzing Automatic Differentiation in Deep-Learning Libraries** ([2302.04351](https://arxiv.org/abs/2302.04351), ICSE 2023). Part read. Differential testing of single API calls in PyTorch, TensorFlow, JAX and OneFlow. 173 bugs, 107 of the confirmed ones in autodiff. It filters out numerical differences as false positives. *Left open:* those filtered differences are the subject here, on a whole model and not on one call.

**[ADBench](https://github.com/microsoft/ADBench)** (Microsoft, archived, last push May 2024) and **[GradBench](https://github.com/gradbench/gradbench)** (active). Repositories read, not papers. Both compare autodiff tools on fixed numeric tasks for speed and correctness. *Left open:* neither asks what a gradient difference does to a conclusion. This repo is called autodiff-bench and has no link to ADBench.

**The Calibration Forward Is Part of the Artifact** ([2612.26652](https://arxiv.org/abs/2612.26652)). Abstract read. PyTorch picks attention kernels that are not reproducible across processes, and quantized builds of one model then differ enough to move a retrieval score from 0.20 to 0.80. The nearest evidence that a kernel choice can change a conclusion. *Left open:* gradients and attribution.

**Certunda** ([2612.12468](https://arxiv.org/abs/2612.12468)). Abstract read. Training and inference engines disagree because they add the same products in a different order. It specifies the exact rounded result. *Left open:* backward passes.

**When Attribution Patching Lies** ([2606.09899](https://arxiv.org/abs/2606.09899)). Main text read. It measures how far a gradient estimate is from the true effect of a patch. *Left open:* it takes the gradient itself as exact. This repo measures the layer underneath.

## The sentence

> Nobody has shown whether the gap between JAX and PyTorch gradients, across precisions and attention kernels, is ever large enough to change which heads an attribution names, beyond how much one system disagrees with itself.

The search found no direct test of this. It is a narrow question and a null is likely at float32. That would still be useful, since people switch frameworks and assume it does not matter.
