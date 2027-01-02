"""A Beta4 fit at a peak of its own, on data for which its likelihood has no
upper limit (``_beta4_maximum``), is a "local maximum". Everything else about
the fit is as it was, and nothing more is said. Seeds were fixed before the
first run."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import keeping_likelihoods
from surpyval.univariate.parametric import optimised_fit
from surpyval.univariate.parametric._likelihood_ratio import (
    ParametricSearches,
)
from surpyval.utils.no_maximum import state_of_checks

#: (Most of these tests' time is that of the likelihood)
likelihoods_kept = keeping_likelihoods()


def lives(running):
    """Forty lives between 2 and 10, the last few still running or not."""
    rng = np.random.default_rng([20261241, int(running)])
    x = 2 + 8 * rng.beta(2.5, 3.5, 40)
    if not running:
        return x, np.zeros(40, int)
    end = np.quantile(x, 0.85)
    return np.minimum(x, end), (x > end).astype(int)


def told(ask):
    """What ``ask`` gives, and the warnings it gave."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = ask()
    return out, [str(w.message) for w in said]


def everything(x, c):
    """The fit, all that is worked out from it, and every warning."""
    model, said = told(lambda: sp.Beta4.fit(x, c=c))
    at = [float(np.median(x))]
    out = [model.params, model.neg_ll(), model.aic(), model.covariance()]
    for ask in (
        lambda: model.cb(at, on="sf"),
        lambda: model.param_cb("alpha"),
        lambda: model.quantile_cb([0.1]),
        lambda: model.cb(at, on="sf", method="lr"),
        lambda: model.cb(
            at, on="sf", method="bootstrap", n_boot=5, random_state=3
        ),
    ):
        bound, more = told(ask)
        out.append(bound)
        said += more
    return model, [np.ravel(v).tolist() for v in out], said


class Profiles:
    """The points of a likelihood-ratio search's profiles, kept from one fit
    to another of the same data: the least of the negative log-likelihood
    with one parameter held, nearly all of such a bound's time. A point is
    taken from the first fit only where all that it is worked out from is the
    same to the last bit: the estimate, the parameter held and its value, and
    the points it is searched from. Every tenth is worked out again all the
    same, and must be the same. All else of the bound, the walks that ask for
    these points among it, is done in full for each fit."""

    def __init__(self):
        self.kept, self.asked_again, self.checked = {}, 0, 0

    def use(self, monkeypatch):
        """Keep them for as long as ``monkeypatch`` holds."""
        real = ParametricSearches._profile_neg_ll

        def solve(searches, idx, value, path, only):
            """The least, what became of the walk's own points, and the
            lowest that was not taken."""
            had = 0 if path is None else len(path.w)
            least = real(searches, idx, value, path=path, only=only)
            if path is None:
                return least, [], None
            new = zip(path.w[had:], path.u[had:], path.f[had:])
            return (
                least,
                [(w, u.tolist(), f) for w, u, f in new],
                (path.guarded_low),
            )

        def kept(searches, idx, value, path=None, only=None):
            w = searches._lr_coords()[0][idx].to_u(value)
            starts, level = [], False
            if path is not None:
                starts, level = path.starts(w), path.beyond_level(w)
            key = (
                np.asarray(searches.params, dtype=float).tobytes(),
                idx,
                float(value).hex(),
                tuple(np.asarray(u, dtype=float).tobytes() for u in starts),
                level,
                path is None,
                (
                    None
                    if only is None
                    else tuple(
                        np.asarray(u, dtype=float).tobytes() for u in only
                    )
                ),
            )
            if key not in self.kept:
                self.kept[key] = solve(searches, idx, value, path, only)
                return self.kept[key][0]
            found = self.kept[key]
            self.asked_again += 1
            if self.asked_again % 10 == 1:
                self.checked += 1
                # (repr: every digit, and a nan is a nan)
                again = solve(searches, idx, value, path, only)
                assert repr(again) == repr(found)
            elif path is not None:
                for at in found[1]:
                    path.add(*at)
                path.guarded_low = found[2]
            return found[0]

        monkeypatch.setattr(ParametricSearches, "_profile_neg_ll", kept)


@pytest.mark.parametrize("running", [False, True])
def test_the_fit_is_as_it_was_but_for_the_word(running, monkeypatch):
    x, c = lives(running)
    profiles = Profiles()
    profiles.use(monkeypatch)
    model, now, said = everything(x, c)
    assert model.maximum == "local maximum" and model._no_highest_point
    assert model.maximum_exists is False
    assert state_of_checks(model) == "not proven"
    text = " ".join(repr(model).split())
    assert "With the ends of the support estimated the likelihood" in text
    monkeypatch.setattr(
        optimised_fit, "support_has_no_ceiling", lambda *args: False
    )
    before, then, said_then = everything(x, c)
    assert before.maximum == "not proven"
    assert now == then
    assert said == said_then
    assert profiles.checked > 20


def test_fit_best_ranks_it_as_it_did(monkeypatch):
    x, c = lives(False)
    ask = lambda: sp.fit_best(x, include=["Beta4", "Normal"])  # noqa: E731
    best, said = told(ask)
    assert not any("a limit of it fits better" in text for text in said)
    monkeypatch.setattr(
        optimised_fit, "support_has_no_ceiling", lambda *args: False
    )
    before, said_then = told(ask)
    assert best.dist.name == before.dist.name
    assert np.array_equal(best.params, before.params)
    assert said == said_then


def test_the_label_stays_where_there_is_an_upper_limit():
    """Failures known only to an interval."""
    x, _ = lives(False)
    low = np.floor(2 * x) / 2
    model, _ = told(lambda: sp.Beta4.fit(xl=low, xr=low + 0.5))
    assert model.maximum == "not proven"
    assert not model._no_highest_point
    assert model.maximum_exists is None


@pytest.mark.parametrize(
    "held", [{"a": 0.0, "b": 12.0}, {"alpha": 2.0, "beta": 3.0}]
)
def test_nothing_is_claimed_of_a_fit_with_parameters_held(held):
    x, _ = lives(False)
    model, _ = told(lambda: sp.Beta4.fit(x, fixed=held))
    assert not model._no_highest_point


def test_the_label_is_saved():
    x, _ = lives(False)
    model, _ = told(lambda: sp.Beta4.fit(x))
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "local maximum" and again._no_highest_point
    assert repr(again).split("Data")[0] == repr(model).split("Data")[0]
