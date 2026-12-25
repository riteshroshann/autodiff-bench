# Lab notebook

## 2026-12-25

Set up the repo. Read the prior work, wrote the preregistration, then the code and 24 tests. No attribution on a real model has been compared. GPT-2 was loaded once, for timing, and only times and the clean metric were printed.

**JAX rounds inside float64.** On the tiny model, JAX with plain attention matches the float64 reference to 1.4e-15. JAX with its own `dot_product_attention` matches only to 1.1e-07. The cause is in the library: a comment in `jax/_src/nn/functions.py` (jax 0.12.2) says "Softmax is always computed in float32". So anyone who turns on float64 to get reference gradients through that function gets float32 softmax. It is documented in the source, so this is a trap and not a bug. It is also below the 1e-6 kill rule, which only applies to the plain kernels anyway.

**Cost of the full experiment.** Measured on this laptop's CPU with other jobs running, GPT-2 small, 25 prompts at a time:

| system | batch of 25 | one prompt |
|---|---|---|
| PyTorch float64 | 2.2 to 2.6 s | 0.3 s |
| JAX float64 | 1.1 to 1.3 s | 0.3 s |
| PyTorch float32 | 1.2 s | 0.2 s |
| JAX float32 | 0.6 s | 0.1 s |
| PyTorch bfloat16, plain | 160 s | 4.4 s |
| JAX bfloat16, plain | 0.7 s | 0.2 s |

At 400 prompts the float systems take about 15 minutes in all. PyTorch in bfloat16 takes about 70 minutes for each kernel, because this CPU has no bfloat16 unit. The fused bfloat16 kernels were not timed separately. Total for GPT-2: about 3 hours, no paid calls and a 0.5 GB download. A GPU run is needed for a claim about GPU kernels.

**Ideas that failed.**
- The filter for GPT-2's stored causal masks matched on `attn.bias` and also dropped the real bias `c_attn.bias`. The tests passed, because the tiny model has no masks. It failed on the first contact with real weights and now has its own test.
- The first toy data sometimes used the same token as right and wrong answer. The metric was then zero and the relative error was 0/0.

**Hostile review.** The three strongest objections.
1. *JAX and PyTorch may not do the same thing when both say bfloat16.* The timings suggest that too: one takes 160 seconds and the other 0.7. XLA may widen to float32 inside an operation. So "bfloat16" names what a user asks for and not one arithmetic. An issue is open to read the compiled program.
2. *Top-10 changes are about ties.* The same-size-noise column measures that, and the preregistration says which sentence to write in that case.
3. *CPU kernels are not what people use.* True. No statement about GPUs is made from a CPU run.
