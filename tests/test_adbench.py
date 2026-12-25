import numpy as np
import pytest

from adbench import REFERENCE, compare, finite_difference, systems, tiny, toy_batches, without_masks
from prompts import NAMES, ioi
from report import compare_flips, flips, holm, relative_error, same_size_noise, top, verdict

# Largest allowed relative error against finite differences of the float64 model.
TOLERANCE = {"float64": 1e-6, "float32": 1e-4, "bfloat16": 0.25}
PARAMS, HEADS = tiny()
BATCH = toy_batches()[0]
ALL = systems(PARAMS, HEADS)


@pytest.fixture(scope="module")
def truth():
    return finite_difference(PARAMS, HEADS, BATCH)


@pytest.mark.parametrize("name", ALL)
def test_every_backend_matches_finite_differences(name, truth):
    _, attribution = ALL[name]
    assert relative_error(attribution(*BATCH), truth) < TOLERANCE[name.split("-")[-1]]


@pytest.mark.parametrize("name", [n for n in ALL if n.endswith("float64")])
def test_float64_forward_passes_agree(name):
    assert np.allclose(ALL[name][0](*BATCH), ALL[REFERENCE][0](*BATCH), atol=1e-10)


def test_attribution_is_zero_when_nothing_is_corrupted():
    clean, _, right, wrong = BATCH
    for name in (REFERENCE, "jax-plain-float64"):
        assert np.abs(ALL[name][1](clean, clean, right, wrong)).max() < 1e-12


@pytest.fixture(scope="module")
def results():
    return compare(PARAMS, HEADS, toy_batches(), repeats=1)


def test_every_system_reports_scores_a_rerun_and_a_cost(results):
    scores, cost = results
    assert set(cost) == set(ALL) and set(scores) == set(ALL) | {"rerun:" + n for n in ALL}
    assert all(np.isfinite(s).all() and s.shape == (32, 2, 4) for s in scores.values())
    assert all(c["peak_bytes"] is None and c["primal_s"] > 0 and c["attribution_s"] > 0 for c in cost.values())


def test_float64_never_changes_the_top_heads(results):
    rows = compare_flips(results[0])
    assert all(r["hit"] == 0 for n, r in rows.items() if n.endswith("float64"))


def test_flips_by_hand():
    truth = np.array([[4.0, 3, 2, 1], [4, 3, 2, 1]])
    other = np.array([[4.0, 3, 2, 1], [4, 1, -5, 1]])
    assert top(truth).tolist() == [[True, True, False, False]] * 2
    assert flips(other, truth).tolist() == [False, True]


def test_same_size_noise_keeps_the_size_of_the_error():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(50, 144))
    scores = truth * (1 + 0.1 * rng.normal(size=truth.shape))
    ratio = relative_error(same_size_noise(scores, truth), truth) / relative_error(scores, truth)
    assert 0.8 < ratio < 1.25


def test_statistics():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert verdict(0.2, 0.3, 0.01) == "changes"
    assert verdict(0.0, 0.01, 1.0) == "no change"
    assert verdict(0.03, 0.09, 0.2) == "undecided"


def test_prompts_repeat_the_wrong_name_and_end_before_the_right_one():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    text = "When After and went to the store park , gave a drink book"
    words = set(text.split()) | set(NAMES.split())
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(sorted(words))}))
    tok.pre_tokenizer = Whitespace()
    clean, corrupt, right, wrong = ioi(tok.compile(), 50, 0)[0]
    assert clean.shape == corrupt.shape and len(clean) == 25
    assert ((clean == wrong[:, None]).sum(1) == 2).all() and ((clean == right[:, None]).sum(1) == 1).all()
    assert not ((corrupt == wrong[:, None]) | (corrupt == right[:, None])).any()


def test_only_the_stored_masks_are_dropped():
    assert set(without_masks(PARAMS | {"h.0.attn.bias": 0, "h.0.attn.masked_bias": 0})) == set(PARAMS)
