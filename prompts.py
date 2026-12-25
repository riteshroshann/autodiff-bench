"""Indirect object prompts: "When Mary and John went to the store, John gave a drink to" should end in Mary."""

import numpy as np

TEMPLATES = [
    "When {a} and {b} went to the store, {s} gave a drink to",
    "After {a} and {b} went to the park, {s} gave a book to",
]
NAMES = "Mary John Tom James Dan Martin Amy Scott Kelly Mark Laura Kevin Sarah Paul Alice Peter Anna Simon Jack Adam"


def ioi(tok, count, seed, size=25):
    """Batches of (clean ids, corrupted ids, right token, wrong token). Corrupted prompts use three fresh names."""
    rng, names, batches = np.random.default_rng(seed), NAMES.split(), []
    word = {n: tok.encode(" " + n).ids for n in names}
    assert all(len(i) == 1 for i in word.values()), "every name must be one token"
    for b in range(count // size):
        clean, corrupt, right, wrong = [], [], [], []
        for row in range(size):
            io, s, x, y, z = rng.permutation(names)[:5]
            a, c = (s, io) if row % 2 else (io, s)
            template = TEMPLATES[b % len(TEMPLATES)]
            clean.append(tok.encode(template.format(a=a, b=c, s=s)).ids)
            corrupt.append(tok.encode(template.format(a=x, b=y, s=z)).ids)
            right.append(word[io][0])
            wrong.append(word[s][0])
        batches.append(tuple(np.array(v) for v in (clean, corrupt, right, wrong)))
    return batches
