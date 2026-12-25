"""One small GPT, written once for PyTorch and once for JAX, and the same attribution read from both.

For each attention head h the score is -dM/dt_h, where t_h slides the head's output from the clean prompt's value to the
corrupted prompt's value and M is a logit difference. This is attribution patching.

uv run python adbench.py demo            a tiny random model, no download
uv run python adbench.py run openai-community/gpt2 400
"""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
import torch
from jax import numpy as jnp

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
SEED = 0
REFERENCE = "torch-plain-float64"


# PyTorch -------------------------------------------------------------------------------------------------------------


def torch_plain(q, k, v):
    scores = (q @ k.mT) / q.shape[-1] ** 0.5
    hidden = torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(hidden, -torch.inf).softmax(-1) @ v


def torch_fused(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


def torch_forward(p, ids, heads, attend, t=None, target=None):
    """Last-position logits, and each layer's head outputs [batch, head, position, width]."""

    def norm(x, w, b):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt() * w + b

    x, seen = p["wte.weight"][ids] + p["wpe.weight"][: ids.shape[1]], []
    for i in range(sum(k.endswith("ln_1.weight") for k in p)):
        h = f"h.{i}."
        y = norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"]) @ p[h + "attn.c_attn.weight"] + p[h + "attn.c_attn.bias"]
        q, k, v = (a.unflatten(-1, (heads, -1)).transpose(1, 2) for a in y.chunk(3, -1))
        z = attend(q, k, v)
        seen.append(z)
        if t is not None:
            z = z + t[:, i, :, None, None] * (target[i] - z).detach()
        x = x + z.transpose(1, 2).flatten(2) @ p[h + "attn.c_proj.weight"] + p[h + "attn.c_proj.bias"]
        y = norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"]) @ p[h + "mlp.c_fc.weight"] + p[h + "mlp.c_fc.bias"]
        y = 0.5 * y * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (y + 0.044715 * y**3)))
        x = x + y @ p[h + "mlp.c_proj.weight"] + p[h + "mlp.c_proj.bias"]
    return norm(x[:, -1], p["ln_f.weight"], p["ln_f.bias"]) @ p["wte.weight"].T, seen


def torch_system(params, heads, attend, dtype, device="cpu"):
    p = {k: torch.tensor(v, dtype=dtype, device=device) for k, v in params.items()}

    def metric(clean, right, wrong, **dials):
        logits, _ = torch_forward(p, clean, heads, attend, **dials)
        row = torch.arange(len(clean), device=device)
        return logits[row, right] - logits[row, wrong]

    def primal(clean, corrupt, right, wrong):
        with torch.no_grad():
            return to_numpy(metric(*(torch.as_tensor(a, device=device) for a in (clean, right, wrong))))

    def attribution(clean, corrupt, right, wrong):
        clean, corrupt, right, wrong = (torch.as_tensor(a, device=device) for a in (clean, corrupt, right, wrong))
        with torch.no_grad():
            target = torch_forward(p, corrupt, heads, attend)[1]
        t = torch.zeros(len(clean), len(target), heads, dtype=dtype, device=device, requires_grad=True)
        (slope,) = torch.autograd.grad(metric(clean, right, wrong, t=t, target=target).sum(), t)
        return -to_numpy(slope)

    def to_numpy(x):  # copying to the host also waits for a GPU to finish
        return x.double().cpu().numpy()

    return primal, attribution


# JAX -----------------------------------------------------------------------------------------------------------------


def jax_plain(q, k, v):
    scores = q @ k.mT / np.asarray(q.shape[-1] ** 0.5, q.dtype)
    seen = jnp.tril(jnp.ones(scores.shape[-2:], bool))
    return jax.nn.softmax(jnp.where(seen, scores, -jnp.inf), axis=-1) @ v


def jax_fused(q, k, v):
    q, k, v = (a.swapaxes(1, 2) for a in (q, k, v))
    return jax.nn.dot_product_attention(q, k, v, is_causal=True).swapaxes(1, 2)


def jax_forward(p, ids, heads, attend, t=None, target=None):
    """The same model as torch_forward, line for line."""

    def norm(x, w, b):
        x = x - x.mean(-1, keepdims=True)
        return x / jnp.sqrt(jnp.square(x).mean(-1, keepdims=True) + 1e-5) * w + b

    x, seen = p["wte.weight"][ids] + p["wpe.weight"][: ids.shape[1]], []
    for i in range(sum(k.endswith("ln_1.weight") for k in p)):
        h = f"h.{i}."
        y = norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"]) @ p[h + "attn.c_attn.weight"] + p[h + "attn.c_attn.bias"]
        q, k, v = (a.reshape(*a.shape[:2], heads, -1).swapaxes(1, 2) for a in jnp.split(y, 3, -1))
        z = attend(q, k, v)
        seen.append(z)
        if t is not None:
            z = z + t[:, i, :, None, None] * jax.lax.stop_gradient(target[i] - z)
        x = x + z.swapaxes(1, 2).reshape(x.shape) @ p[h + "attn.c_proj.weight"] + p[h + "attn.c_proj.bias"]
        y = norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"]) @ p[h + "mlp.c_fc.weight"] + p[h + "mlp.c_fc.bias"]
        y = 0.5 * y * (1 + jnp.tanh((2 / np.pi) ** 0.5 * (y + 0.044715 * y**3)))
        x = x + y @ p[h + "mlp.c_proj.weight"] + p[h + "mlp.c_proj.bias"]
    return norm(x[:, -1], p["ln_f.weight"], p["ln_f.bias"]) @ p["wte.weight"].T, seen


def jax_system(params, heads, attend, dtype):
    p = {k: jnp.asarray(v, dtype) for k, v in params.items()}

    def metric(t, p, clean, right, wrong, target=None):
        logits, _ = jax_forward(p, clean, heads, attend, t, target)
        row = jnp.arange(len(clean))
        return logits[row, right] - logits[row, wrong]

    @jax.jit
    def forward(p, clean, corrupt, right, wrong):
        return metric(None, p, clean, right, wrong)

    @jax.jit
    def backward(p, clean, corrupt, right, wrong):
        target = jax_forward(p, corrupt, heads, attend)[1]
        t = jnp.zeros((len(clean), len(target), heads), dtype)
        return -jax.grad(lambda t: metric(t, p, clean, right, wrong, target).sum())(t)

    return tuple(lambda *batch, f=f: np.asarray(f(p, *batch).astype(jnp.float64)) for f in (forward, backward))


# The comparison ------------------------------------------------------------------------------------------------------


def systems(params, heads):
    """name -> (primal, attribution). Names read framework-kernel-precision."""
    out = {}
    for precision in ("float64", "float32", "bfloat16"):
        for kernel, a, b in (("plain", torch_plain, jax_plain), ("fused", torch_fused, jax_fused)):
            out[f"torch-{kernel}-{precision}"] = torch_system(params, heads, a, getattr(torch, precision))
            out[f"jax-{kernel}-{precision}"] = jax_system(params, heads, b, getattr(jnp, precision))
    return out


def finite_difference(params, heads, batch, step=1e-4):
    """The same score by central differences on the float64 reference. No autodiff involved."""
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    clean, corrupt, right, wrong = map(torch.as_tensor, batch)
    row, out = torch.arange(len(clean)), []
    with torch.no_grad():
        source, target = (torch_forward(p, x, heads, torch_plain)[1] for x in (clean, corrupt))
        for layer in range(len(source)):
            for h in range(heads):
                ends = []
                for sign in (1, -1):
                    t = torch.zeros(len(clean), len(source), heads, dtype=torch.float64)
                    t[:, layer, h] = sign * step
                    logits, _ = torch_forward(p, clean, heads, torch_plain, t, target)
                    ends.append(logits[row, right] - logits[row, wrong])
                out.append((ends[1] - ends[0]) / (2 * step))
    return torch.stack(out, 1).reshape(len(clean), len(source), heads).numpy()


def compare(params, heads, batches, repeats=3):
    """Scores from every system on every prompt, the same again one prompt at a time, and times on the first batch."""
    out, cost = {}, {}
    for name, (primal, attribution) in systems(params, heads).items():
        out[name] = np.concatenate([attribution(*b) for b in batches])
        ones = [tuple(a[i : i + 1] for a in b) for b in batches for i in range(len(b[0]))]
        out["rerun:" + name] = np.concatenate([attribution(*b) for b in ones])
        clock = []
        for f in (primal, attribution):
            f(*batches[0])  # once to compile and warm up
            times = []
            for _ in range(repeats):
                began = time.perf_counter()
                f(*batches[0])
                times.append(time.perf_counter() - began)
            clock.append(float(np.median(times)))
        # Peak memory has no trustworthy counter for both frameworks on a CPU, so it is left empty and never guessed.
        cost[name] = dict(primal_s=clock[0], attribution_s=clock[1], peak_bytes=None)
    return out, cost


def save(path, model, revision, scores, cost):
    head = dict(
        model=model,
        revision=revision,
        seed=SEED,
        prompts=len(scores[REFERENCE]),
        device="cpu",
        cost=cost,
        versions={p: version(p) for p in ("jax", "jaxlib", "torch", "numpy")},
    )
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, head=json.dumps(head), **scores)


def tiny(layers=2, heads=4, width=32, vocab=60, positions=16):
    """Random weights with the names and shapes of GPT-2."""
    rng, p = np.random.default_rng(SEED), {}
    p["wte.weight"], p["wpe.weight"] = rng.normal(0, 0.3, (vocab, width)), rng.normal(0, 0.1, (positions, width))
    shapes = {"attn.c_attn": (width, 3 * width), "attn.c_proj": (width, width)}
    shapes |= {"mlp.c_fc": (width, 4 * width), "mlp.c_proj": (4 * width, width)}
    norms = ["ln_f"] + [f"h.{i}.ln_{j}" for i in range(layers) for j in (1, 2)]
    for i in range(layers):
        for k, shape in shapes.items():
            p[f"h.{i}.{k}.weight"] = rng.normal(0, 0.2, shape)
            p[f"h.{i}.{k}.bias"] = rng.normal(0, 0.02, shape[1])
    for n in norms:
        p[n + ".weight"], p[n + ".bias"] = rng.normal(1, 0.1, width), rng.normal(0, 0.1, width)
    return p, heads


def toy_batches(count=32, size=16, length=10, vocab=60):
    rng, out = np.random.default_rng(SEED + 1), []
    for _ in range(count // size):
        right = rng.integers(0, vocab, size)
        wrong = (right + rng.integers(1, vocab, size)) % vocab  # never the same token, or the metric is always zero
        out.append((*rng.integers(0, vocab, (2, size, length)), right, wrong))
    return out


def without_masks(params):
    """GPT-2 checkpoints store the causal mask as h.0.attn.bias, next to the real bias h.0.attn.c_attn.bias."""
    return {k: v for k, v in params.items() if not k.endswith((".attn.bias", ".attn.masked_bias"))}


def run(name, count):
    from huggingface_hub import hf_hub_download, model_info
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer

    from prompts import ioi

    revision = model_info(name).sha
    get = lambda f: hf_hub_download(name, f, revision=revision)  # noqa: E731
    heads = json.loads(Path(get("config.json")).read_text())["n_head"]
    params = without_masks(load_file(get("model.safetensors")))
    scores, cost = compare(params, heads, ioi(Tokenizer.from_file(get("tokenizer.json")).compile(), count, SEED))
    path = HERE / "runs" / f"{name.split('/')[-1]}.npz"
    save(path, name, revision, scores, cost)
    print("wrote", path.relative_to(HERE))


def demo():
    from report import summary

    params, heads = tiny()
    print("A random 2-layer model. This shows that every step runs, and nothing about real models.\n")
    summary(*compare(params, heads, toy_batches()))


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        demo()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        sys.exit(__doc__)
