"""Round 3: the fallback condition of Proposition 5, its candidate-set version, and recency updates."""

import numpy as np
import pytest
import torch

from anti_atom_density import falls_back


def net_mass(scores, retracted, tau):
    """Signed read computed directly: the record, its anti-atom, and the remaining records."""
    k = np.exp((scores - scores.max()) / tau)
    a = k[retracted]
    positive, negative = k.sum(), a
    return (positive - negative) / (positive + negative)


def test_reviewer_example_answers_although_retracted_key_is_nearest():
    tau = 0.07
    s = tau * np.log(np.array([1.0, 0.9, 0.9, 0.9]))
    assert net_mass(s, 0, tau) == pytest.approx(2.7 / 4.7)
    assert not bool(falls_back(torch.tensor(s)[None], torch.tensor([0]), tau)[0])


@pytest.mark.parametrize("tau", [0.03, 0.07, 0.2])
def test_condition_matches_direct_net_mass(tau):
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        s = rng.uniform(-0.2, 0.9, size=rng.integers(2, 60))
        i = int(rng.integers(len(s))) if rng.random() < 0.5 else int(s.argmax())
        direct = net_mass(s, i, tau) < 0.5
        assert bool(falls_back(torch.tensor(s)[None], torch.tensor([i]), tau)[0]) == direct
        seen.add(bool(direct))
    assert seen == {True, False}


def test_sufficient_and_necessary_score_conditions():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        tau = rng.uniform(0.02, 0.2)
        rest = rng.uniform(-0.2, 0.9, size=rng.integers(2, 40))
        star = rng.uniform(-0.2, 1.0)
        s = np.concatenate([[star], rest])
        fb = net_mass(s, 0, tau) < 0.5
        if rest.max() < star - tau * np.log(len(rest) / 2):
            assert fb
        if fb:
            assert rest.max() < star + tau * np.log(2)


def test_zero_temperature_limit_is_nearest_key_rule():
    rng = np.random.default_rng(2)
    for _ in range(200):
        s = rng.permutation(np.linspace(0.0, 1.0, 11))
        assert (net_mass(s, 0, 1e-3) < 0.5) == (s.argmax() == 0)


def test_candidate_truncation_never_removes_a_fallback():
    rng = np.random.default_rng(3)
    for _ in range(500):
        s = np.sort(rng.uniform(0, 1, size=40))[::-1]
        i = int(rng.integers(10))
        if net_mass(s, i, 0.07) < 0.5:
            assert net_mass(s[:10], i, 0.07) < 0.5


def test_null_atom_and_anti_atom_condition():
    rng = np.random.default_rng(4)
    for _ in range(300):
        zo, a, n = rng.uniform(0.01, 5, size=3)
        assert (zo / (zo + 2 * a + n) < 0.5) == (zo < 2 * a + n)


def test_recency_condition():
    rng = np.random.default_rng(5)
    for _ in range(300):
        old, new, w, tau = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(1, 50), 0.07
        assert (w * np.exp(new / tau) > np.exp(old / tau)) == (old - new < tau * np.log(w))
