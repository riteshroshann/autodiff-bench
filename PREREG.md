# Preregistration

Written 2026-12-25, before any real model was differentiated. Later changes go under Deviations with a date. The text above that section is not edited.

**Claim.** The choice of framework, precision or attention kernel changes gradients enough to change which attention heads an attribution names.

**The number that would prove it wrong.** For every system tested, the share of prompts whose top-10 heads differ from the float64 reference, minus the same share for that system against its own rerun, has a 95% interval that ends below 0.05.

**Systems.** PyTorch and JAX, each with a plain softmax attention and its built-in fused attention, each in float64, float32 and bfloat16. The reference is PyTorch, plain, float64. One model definition is written line for line in both. The reference itself is checked against central finite differences, which use no autodiff.

**Score.** Attribution patching on indirect object prompts, one number per head per prompt, as in the attribution-gap repo. Same weights, same token ids, same corrupted prompts everywhere.

**Main metric.** Share of 400 prompts where the set of the ten largest heads is not the reference's.

**Control.** The same system run again one prompt at a time, compared with its own batched run. This is the disagreement a user would get without changing anything they would report.

**Also reported.** Relative gradient error. Whether the top-10 set of the average over all prompts changes, which is what a paper would print. Time relative to the forward pass. Peak memory only where a counter exists, otherwise null. None of these can rescue the main claim.

**Sample size.** `power.py`. With 400 prompts and a control rate of 2%, an excess of 5 points is found with power 0.83 after correction for three contrasts. With a control rate of 10% it takes an excess of 10 points for power 0.93. The Holm correction in the analysis is over all eleven systems, so the real power is a little lower.

**Test.** Exact McNemar test on prompts, Holm-corrected over the eleven systems. Interval: 95% bootstrap over prompts.

**Decision.** "Changes" for a system if the corrected p is below 0.05 and the excess is at least 0.05. "No change" if the interval ends below 0.05. Otherwise undecided.

**Models.** GPT-2 small first. Three models from two families before any general statement. The other two are named in NOTES.md before they are run.

**Exclusions.** None. Prompts the model gets wrong stay in.

**Strongest boring explanation.** The tenth and eleventh heads are nearly tied, so any noise swaps them. The same-size-noise column deals each system's own errors to random heads and counts again. If that column is as high, the finding is that bfloat16 is noisy near ties, and not that one system is wrong in some special way. The write-up has to say which.

**Kill rule.** Stop if float64 JAX and float64 PyTorch disagree by more than 1e-6 relative error, since the two models are then not the same model.

**My prediction:**

## Deviations

None.
