"""The log-likelihood of a panel fit on the forward clock is that of its
estimates, by an integral of its own (#2357)."""

import re
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval.multistate import ParametricPanelMultiState


def _fit(paths):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricPanelMultiState.fit(
            [0, 1, 2, 3] * len(paths),
            list("".join(paths)),
            np.repeat(np.arange(len(paths)), 4),
            transitions=[("A", "B"), ("B", "C")],
            dist=sp.Weibull,
        )


def _neg_ll(model, paths):
    ab, bc = (
        sp.Weibull.from_params(list(p))
        for p in np.reshape(np.ravel(model.params), (2, 2))
    )

    def chance(move, s, t):
        stay = ab.sf(t) / ab.sf(s)
        kept = bc.sf(t) / bc.sf(s)
        one = {"AA": stay, "BB": kept, "BC": 1 - kept, "CC": 1.0}
        if move in one:
            return one[move]
        ill = quad(
            lambda u: ab.df(u) / ab.sf(s) * bc.sf(t) / bc.sf(u),
            s,
            t,
            epsabs=0,
            epsrel=1e-12,
        )[0]
        return ill if move == "AB" else 1 - stay - ill

    return -sum(
        np.log(chance(p[k : k + 2], k, k + 1)) for p in paths for k in range(3)
    )


@pytest.mark.parametrize(
    "paths",
    [
        ["AABB", "ABBC", "AAAB", "AABC"],
        ["AAAA", "AAAA", "AAAB", "AABC", "AABC", "AAAB"],
    ],
)
def test_the_likelihood_is_that_of_the_estimates(paths):
    model = _fit(paths)
    assert model.neg_ll() == pytest.approx(_neg_ll(model, paths), abs=1e-7)


def test_fit_bayes_takes_the_two_likelihoods_for_the_same():
    """It compares the fit's log-likelihood with its own first, and stopped
    there. Four units are then too few for its approximation, and it says so.
    """
    paths = ["AABB", "ABBC", "AAAB", "AABC"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="No credible interval can be"):
            ParametricPanelMultiState.fit_bayes(
                [0, 1, 2, 3] * 4,
                list("".join(paths)),
                np.repeat(np.arange(4), 4),
                transitions=[("A", "B"), ("B", "C")],
                dist=sp.Weibull,
                priors={
                    "alpha": sp.prior.between(0.5, 8),
                    "beta": sp.prior.between(0.5, 15),
                },
            )


def test_and_so_on_random_samples():
    rng = np.random.default_rng(2357)
    tried = 0
    while tried < 12:
        paths = []
        for _ in range(int(rng.integers(4, 7))):
            a = int(rng.integers(1, 5))
            b = a + int(rng.integers(1, 4))
            paths.append(("A" * a + "B" * (b - a) + "CCCC")[:4])
        if "AB" not in "".join(p + "|" for p in paths) or not any(
            "BC" in p for p in paths
        ):
            continue
        model = _fit(paths)
        if model.maximum == "no finite maximum" or np.max(model.params) > 40:
            continue  # (no estimate at which to compare)
        tried += 1
        assert model.neg_ll() == pytest.approx(
            _neg_ll(model, paths), abs=1e-7
        ), paths


@pytest.mark.parametrize(
    "off, said",
    [
        (None, r"likelihood is off by up to \d"),
        (np.inf, "likelihood is 0 in a step"),
    ],
)
def test_a_likelihood_that_does_not_settle_is_told(monkeypatch, off, said):
    """The first grid kept to the end, and a likelihood that is not a number
    on a grid of its own."""
    from surpyval.multistate import _panel_likelihood

    likelihood = _panel_likelihood.ForwardPanelLikelihood
    plan, neg_ll = likelihood.plan, likelihood.neg_ll
    planned = []

    def first_only(self, models):
        if not planned or planned[0] is not self:
            plan(self, models)
        if not planned:
            planned.append(self)

    def own(self, models):
        if off is not None and planned and planned[0] is not self:
            return off
        return neg_ll(self, models)

    # (the first search alone: a second would be on a grid of its own)
    monkeypatch.setattr(
        ParametricPanelMultiState, "_middle_starts", lambda *a: []
    )
    monkeypatch.setattr(likelihood, "plan", first_only)
    monkeypatch.setattr(likelihood, "neg_ll", own)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ParametricPanelMultiState.fit(
            [0, 1, 2, 3] * 6,
            list("AAAAAAAAAAABAABCAABCAAAB"),
            np.repeat(np.arange(6), 4),
            transitions=[("A", "B"), ("B", "C")],
            dist=sp.Weibull,
        )
    assert model.maximum == "unverified"
    assert any(re.search(said, str(w.message)) for w in caught)
