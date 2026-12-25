"""How many prompts are needed? Exact binomial, no simulation.

A flip is a prompt whose top-10 heads differ from the float64 reference. The claim needs an excess of 5 points over
the control. The table gives the chance that a one-sided 97.5% bound clears 0 when the true excess is as shown, taking
a control flip rate and treating prompts as independent pairs, of which only the discordant ones carry information.
"""

from math import comb


def two_sided_p(up, down):
    """Exact McNemar test."""
    n, k = up + down, min(up, down)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def power(prompts, control, excess, alpha=0.05 / 3):
    """Chance of p <= alpha when flips occur independently at rates control + excess and control."""
    p, q = control + excess, control
    up, down = p * (1 - q), q * (1 - p)  # chance that only one of the two flips
    total = 0.0
    for n in range(prompts + 1):
        chance = comb(prompts, n) * (up + down) ** n * (1 - up - down) ** (prompts - n)
        if chance < 1e-9:
            continue
        share = up / (up + down) if up + down else 0.5
        hits = sum(
            comb(n, k) * share**k * (1 - share) ** (n - k)
            for k in range(n + 1)
            if k > n - k and two_sided_p(k, n - k) <= alpha
        )
        total += chance * hits
    return total


if __name__ == "__main__":
    print("prompts  control  excess  power")
    for prompts in (200, 400):
        for control, excess in [(0.02, 0.0), (0.02, 0.05), (0.10, 0.05), (0.10, 0.10), (0.30, 0.10)]:
            print(f"{prompts:7d}  {control:7.2f}  {excess:6.2f}  {power(prompts, control, excess):5.2f}")
