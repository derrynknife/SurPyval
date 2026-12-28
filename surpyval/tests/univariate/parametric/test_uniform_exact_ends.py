"""The ends of a Uniform fitted to failures with weights, with an end held or
with a limited share are the first and the last failure (#2523): a general
search ran for these, and stopped at 0.0013 for failures at 3, 5 and 9."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp

INF = np.inf


def _log_likelihood(data, a, b, share=1.0):
    """Straight from the definition, on rows ``(x, c, weight, tl, tr)``."""

    def failed_by(t):
        return share * min(max((t - a) / (b - a), 0.0), 1.0)

    total = 0.0
    for x, c, weight, tl, tr in data:
        window = (1.0 if tr == INF else failed_by(tr)) - failed_by(tl)
        inside = a <= x <= b
        chance = 1.0 - failed_by(x) if c else share / (b - a) * inside
        if not (chance > 0 and window > 0):
            return -INF
        total += weight * np.log(chance / window)
    return total


def _best_near(rows, first, last, held=None):
    """The highest log-likelihood on a wide grid of ends and shares."""
    held = held or {}
    out = np.r_[0.0, np.geomspace(1e-6, 30.0, 14)]
    starts = [held["a"]] if "a" in held else first - out
    ends = [held["b"]] if "b" in held else last + out
    return max(
        _log_likelihood(rows, a, b, share)
        for a in starts
        for b in ends
        for share in np.linspace(0.01, 1.0, 100)
    )


@pytest.mark.parametrize(
    "more",
    [
        dict(w=[2, 2, 2]),
        dict(w=[0.5, 2, 1]),
        dict(w=[0.5, 2, 1], n=[2, 1, 3]),
        dict(w=[1, 2, 0.5], tl=[1, 2, 4], tr=[9, 12, 20]),
        dict(w=[1e-3, 1e3, 1.0]),
    ],
)
def test_with_weights_the_ends_are_the_first_and_last_failure(more):
    model = sp.Uniform.fit([3, 5, 9], **more)
    assert model.params.tolist() == [3.0, 9.0]
    assert model.maximum == "verified"
    assert model.maximum_exists is True
    again = sp.Parametric.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.params.tolist() == [3.0, 9.0]


def test_the_scale_of_the_unit_of_time_is_kept():
    for unit in (1e-6, 1e6):
        x = np.array([3.0, 5.0, 9.0]) * unit
        model = sp.Uniform.fit(x, w=[1, 2, 1])
        assert model.params.tolist() == [x[0], x[-1]]


def test_a_bootstrap_with_weights_draws_from_the_failures():
    x = [3.0, 5.0, 6.0, 7.5, 9.0]
    model = sp.Uniform.fit(x, w=[1, 2, 1, 1, 2])
    low, high = np.ravel(
        model.param_cb("a", method="bootstrap", n_boot=200, random_state=1)
    )
    # (the ends of a refit are failures drawn; the search gave 0.001)
    assert 3.0 <= low <= high <= 9.0


@pytest.mark.parametrize("w", [None, [1, 2, 1]])
@pytest.mark.parametrize(
    "held, ends",
    [({"a": 2.0}, [2.0, 9.0]), ({"b": 10.0}, [3.0, 10.0])],
)
def test_with_an_end_held_the_other_is_a_failure(held, ends, w):
    model = sp.Uniform.fit([3, 5, 9], fixed=held, w=w)
    assert model.params.tolist() == ends
    assert model.maximum == "verified"
    if w is None:
        name = "b" if "a" in held else "a"
        low, high = np.ravel(model.param_cb(name, method="lr"))
        assert (low if name == "b" else high) == ends[name == "b"]


LIMITED = {
    "one still running after": dict(x=[3, 5, 9, 12], c=[0, 0, 0, 1]),
    "between and after": dict(x=[3, 5, 9, 6, 12], c=[0, 0, 0, 1, 1]),
    "between only": dict(x=[3, 5, 9, 6], c=[0, 0, 0, 1]),
    "none": dict(x=[3, 5, 9], c=[0, 0, 0]),
    "many": dict(x=[3, 5, 9, 8.9], c=[0, 0, 0, 1], n=[1, 1, 1, 20]),
    "before": dict(x=[3, 5, 9, 1, 12], c=[0, 0, 0, 1, 1]),
    "at the last failure": dict(x=[3, 5, 9, 9], c=[0, 0, 0, 1]),
    "weights": dict(x=[3, 5, 9, 6, 12], c=[0, 0, 0, 1, 1], w=[1, 2, 1, 1, 2]),
    "late entry": dict(
        x=[3, 5, 9, 6, 12], c=[0, 0, 0, 1, 1], tl=[1, 2, 4, 2, 1]
    ),
    "later entry": dict(
        x=[3, 5, 9, 6, 12, 7],
        c=[0, 0, 0, 1, 1, 1],
        tl=[2.5, 4.5, 8, 5.5, 7, 3],
    ),
    "windows that end": dict(
        x=[3, 5, 9, 6, 12],
        c=[0, 0, 0, 1, 1],
        tr=[9, 7, 10, INF, INF],
    ),
    "a held": dict(x=[3, 5, 9, 6, 12], c=[0, 0, 0, 1, 1], fixed={"a": 2.0}),
    "b held": dict(x=[3, 5, 9, 6, 12], c=[0, 0, 0, 1, 1], fixed={"b": 10.0}),
}


@pytest.mark.parametrize("name", LIMITED)
def test_with_a_limited_share_the_ends_are_failures_too(name):
    data = LIMITED[name]
    held = data.get("fixed", {})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*effective sample size")
        model = sp.Uniform.fit(**data, lfp=True)
    a, b = held.get("a", 3.0), held.get("b", 9.0)
    assert model.params.tolist() == [a, b]
    x, size = data["x"], len(data["x"])
    weight = np.ones(size) * data.get("n", 1.0) * data.get("w", 1.0)
    rows = list(
        zip(
            x,
            data["c"],
            weight,
            data.get("tl", [-INF] * size),
            data.get("tr", [INF] * size),
            strict=True,
        )
    )
    own = _log_likelihood(rows, a, b, model.lfp_p)
    assert -model.neg_ll() == pytest.approx(own, abs=1e-9)
    assert own >= _best_near(rows, 3.0, 9.0, held) - 1e-9
    # (the share is proven where every unit is at risk from the start on)
    windows = "tl" in data or "tr" in data
    assert model.maximum == ("not proven" if windows else "verified")


def test_the_share_of_units_that_all_ran_past_the_last_failure():
    model = sp.Uniform.fit(
        [3, 5, 9, 12, 13], c=[0, 0, 0, 1, 1], n=[1, 2, 3, 1, 1], lfp=True
    )
    # 6 of 8 failed
    assert model.lfp_p == pytest.approx(0.75, rel=1e-12)


def test_what_is_refused_or_searched_is_as_it_was():
    with pytest.raises(ValueError, match="does not support censored"):
        sp.Uniform.fit([3, 5, 9, 12], c=[0, 0, 0, 1])
    # an end held inside the failures: no likelihood, and the fit says so
    with pytest.warns(UserWarning, match="MLE Failed"):
        sp.Uniform.fit([3, 5, 9], fixed={"a": 4.0})
    model = sp.Uniform.fit([3, 5, 9], fixed={"a": 2.0, "b": 10.0})
    assert model.optimizer == "all parameters fixed"
    # a unit that entered after the last failure rules out a share of 1, to
    # which the likelihood rises
    late = sp.Uniform.fit(
        [3, 5, 9, 15], c=[0, 0, 0, 1], tl=[1, 1, 1, 14], lfp=True
    )
    assert np.isfinite(late.neg_ll())
    assert late.maximum != "verified"
