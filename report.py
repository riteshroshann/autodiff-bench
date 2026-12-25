"""Every number from the saved scores in runs/. The analysis is the one in PREREG.md.

uv run python report.py runs/gpt2.npz
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adbench import REFERENCE
from power import two_sided_p

TOP = 10
MARGIN = 0.05


def top(scores, k=TOP):
    """Which heads are in the top k by size, for each prompt. [prompt, head] of true and false."""
    size = np.abs(scores.reshape(len(scores), -1))
    k = min(k, size.shape[1] // 2)
    return size.argsort(1, kind="stable").argsort(1) >= size.shape[1] - k


def flips(scores, truth):
    """Prompts whose set of top heads is not the reference's."""
    return (top(scores) != top(truth)).any(1)


def same_size_noise(scores, truth, seed=0):
    """The reference plus this system's own errors, dealt to other heads at random. Same size, no structure."""
    rng, error = np.random.default_rng(seed), (scores - truth).reshape(len(truth), -1)
    relative = error / (np.abs(truth.reshape(len(truth), -1)) + 1e-300)
    return truth.reshape(len(truth), -1) * (1 + rng.permuted(relative, axis=1))


def relative_error(scores, truth):
    """Median over prompts of |error| / |reference|, both as vectors over heads."""
    error, size = ((x.reshape(len(x), -1) ** 2).sum(1) ** 0.5 for x in (scores - truth, truth))
    return float(np.median(error / size))


def interval(up, down, draws=10_000, seed=0):
    """Mean of up minus down with a 95% bootstrap interval over prompts."""
    gap = up.astype(float) - down
    means = np.random.default_rng(seed).choice(gap, size=(draws, len(gap))).mean(1)
    return gap.mean(), *np.percentile(means, [2.5, 97.5])


def holm(ps):
    order, out, worst = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


def verdict(gap, high, p):
    """The decision rule from PREREG.md."""
    if p < 0.05 and gap >= MARGIN:
        return "changes"
    return "no change" if high < MARGIN else "undecided"


def compare_flips(scores):
    """For each system: flips against the reference, against itself one prompt at a time, and with same-size noise."""
    truth, rows = scores[REFERENCE], {}
    for name in (n for n in scores if ":" not in n and n != REFERENCE):
        hit = flips(scores[name], truth)
        rerun = flips(scores["rerun:" + name], scores[name])
        noise = flips(same_size_noise(scores[name], truth), truth)
        p = two_sided_p(int((hit & ~rerun).sum()), int((~hit & rerun).sum()))
        rows[name] = dict(
            error=relative_error(scores[name], truth),
            hit=hit.mean(),
            rerun=rerun.mean(),
            noise=noise.mean(),
            gap=interval(hit, rerun),
            p=p,
            average=bool(flips(scores[name].mean(0)[None], truth.mean(0)[None])[0]),
        )
    for row, p in zip(rows.values(), holm([r["p"] for r in rows.values()]), strict=True):
        row["p"] = p
    return rows


def summary(scores, cost):
    print("Top heads changed: share of prompts whose top heads differ from the float64 reference.")
    print("Rerun: the same system fed one prompt at a time. Noise: random error of the same size.\n")
    print(
        "system                  error  changed  rerun  noise  changed minus rerun    corrected p  on average    cost"
    )
    rows = compare_flips(scores)
    for name, r in rows.items():
        gap, low, high = r["gap"]
        times = cost[name]["attribution_s"] / cost[name]["primal_s"]
        print(
            f"{name:20s}  {r['error']:.1e}  {r['hit']:7.1%}  {r['rerun']:5.1%}  {r['noise']:5.1%}"
            f"  {gap:+.2f} [{low:+.2f}, {high:+.2f}]  {r['p']:11.4f}  {'changed' if r['average'] else 'same':10s}"
            f"  {times:4.1f}x  {verdict(gap, high, r['p'])}"
        )
    return rows


def figure(rows, path, title):
    """Error size against how often the top heads change."""
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for name, r in rows.items():
        framework, kernel, _ = name.split("-")
        ax.plot(
            max(r["error"], 1e-17),
            r["hit"] * 100,
            "o" if framework == "torch" else "s",
            color="#c4482b" if framework == "torch" else "#2f5d8a",
            mfc="none" if kernel == "fused" else None,
            label=f"{framework}, {kernel}" if name.endswith("float32") else None,
        )
    ax.set(xscale="log", xlabel="relative gradient error against float64", ylabel="prompts whose top heads change (%)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(paths):
    for path in paths:
        data = dict(np.load(path))
        head = json.loads(str(data.pop("head")))
        print(f"\n{head['model']}, {head['prompts']} prompts, {head['device']}\n")
        rows = summary(data, head["cost"])
        picture = head["model"].split("/")[-1] + ".png"
        figure(rows, picture, f"{head['model']}, {head['prompts']} prompts")
        print("\nwrote", picture)


if __name__ == "__main__":
    main(sys.argv[1:]) if sys.argv[1:] else sys.exit(__doc__)
