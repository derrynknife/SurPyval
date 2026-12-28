"""A hazard of a parametric panel multi-state fit that runs to 0.

The maximum of the likelihood over the closed set of hazards (``>= 0``)
is at the edge where the likelihood with the hazard at 0 (the model
without that transition, the others at the fit) is at least the fit's:
the first-order condition of a maximum on the boundary of the parameter
space (Self and Liang 1987). The fit then has no finite maximum, and says
which transition runs to 0 (``parametric_panel.flag_run_off``). At an
interior maximum the edge is strictly lower, so a well-posed fit is not
touched, nor is a transition with no move seen whose hazard the hidden
paths through it determine.
"""

import warnings

import numpy as np
import pytest

from surpyval import (
    CustomDistribution,
    Exponential,
    ExponentialPH,
    Weibull,
    WeibullAFT,
    WeibullPH,
)
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
    parametric_panel,
)
from surpyval.multistate.parametric_panel import (
    _the_lost_rates,
    observed_moves,
)
from surpyval.tests.multistate.test_parametric_panel_bootstrap import (
    ID,
    _draws,
    _illness_death,
    _rows_of,
)
from surpyval.utils.no_maximum import fit_anyway

fit = ParametricPanelMultiState.fit


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [str(w.message) for w in caught]


def _no_maximum(messages):
    return [m for m in messages if m.startswith("No finite maximum")]


def test_a_transition_never_seen_and_unreachable_runs_to_0():
    """A -> B seen in every unit that moves, A -> C never (and C can only
    be entered from A, where it would be seen): the hazard of A -> C runs
    to 0, named in the one warning."""
    tm = TransitionMatrix([("A", "B"), ("A", "C")])
    x, s, i = [], [], []
    for u in range(20):
        x += [0.0, 1.0, 2.0]
        s += ["A", "A", "B"] if u % 2 else ["A", "B", "B"]
        i += [u] * 3
    d = dict(x=np.array(x), s=np.array(s, dtype=object), i=np.array(i))
    model, messages = _caught(
        lambda: fit(**d, transitions=tm, dist=Exponential)
    )
    assert model.maximum == "no finite maximum"
    assert model._joint.run_off == (1,)
    (said,) = _no_maximum(messages)
    assert "the hazard of 1 of the 2 transitions runs to 0, A -> C" in said
    assert "leave the transition out of 'transitions'" in said
    # its parameters' variances are nan, the other's conditional on it
    cov = model.covariance()
    assert np.isnan(cov[1, 1]) and np.isnan(cov[0, 1])
    assert np.isfinite(cov[0, 0]) and cov[0, 0] > 0
    # the regression has the same check: a covariate of the unit (1 in
    # every third one, which does not separate A -> B's moves), and both
    # of A -> C's parameters nan
    d["Z"] = np.repeat(np.arange(20) % 3 == 0, 3).astype(float)
    reg, messages = _caught(
        lambda: ParametricPanelMultiStateRegression.fit(
            **d, transitions=tm, model=ExponentialPH
        )
    )
    assert reg.maximum == "no finite maximum"
    assert reg._joint.run_off == (1,)
    assert "A -> C" in _no_maximum(messages)[0]
    cov = reg.covariance()
    assert np.all(np.isnan(cov[2:4])) and np.all(np.isnan(cov[:, 2:4]))
    assert np.all(np.isfinite(cov[:2, :2]))
    # saved and read back, the run-off is kept
    restored = ParametricPanelMultiStateRegression.from_dict(reg.to_dict())
    assert restored.maximum == "no finite maximum"
    assert restored._joint.run_off == (1,)


def test_a_hidden_transition_with_an_interior_maximum_is_not_flagged():
    """A -> B is never seen between two visits (the units that start in A
    are seen in A or C), but A -> B -> C is the only way to C, so its
    hazard is that of leaving A, and its maximum is interior: with it at
    0 the moves to C are impossible."""
    tm = TransitionMatrix([("A", "B"), ("B", "C")])
    x, s, i, u = [], [], [], 0
    for first, rate in (("A", 0.5), ("B", 2.0)):
        for t in (0.5, 1.0, 2.0):
            stay = int(round(20 * np.exp(-rate * t)))
            for k in range(20):
                x += [0.0, t]
                s += [first, first if k < stay else "C"]
                i += [u, u]
                u += 1
    d = dict(x=np.array(x), s=np.array(s, dtype=object), i=np.array(i))
    model, messages = _caught(
        lambda: fit(**d, transitions=tm, dist=Exponential)
    )
    assert observed_moves(model._panel)[0] == 0
    assert model.maximum == "not proven"
    assert model._joint.run_off == ()
    assert not _no_maximum(messages)
    assert 0.3 < model.models[("A", "B")].params[0] < 0.8


@pytest.mark.parametrize("draw", [2, 9])
def test_recovery_resamples_without_a_death_run_to_0(draw):
    """The 20-unit illness-death fixture with recovery (forward clock):
    the resamples of ``random_state=0`` with no healthy -> dead move,
    which were labelled 'verified' (draw 2) and 'unverified' (draw 9)."""
    from surpyval.tests.multistate.test_parametric_panel_cycles import (
        TM as CYCLES,
    )
    from surpyval.tests.multistate.test_parametric_panel_cycles import (
        _markov_visits,
    )

    d = _markov_visits(20, 7)
    rows = _rows_of(d, _draws(20, 12, 0)[draw])
    model, messages = _caught(
        lambda: fit(**rows, transitions=CYCLES, dist=Exponential)
    )
    h = CYCLES.transitions.index(("healthy", "dead"))
    assert observed_moves(model._panel)[h] == 0
    assert model.maximum == "no finite maximum"
    assert model._joint.run_off == (h,)
    (said,) = _no_maximum(messages)
    assert "1 of the 4 transitions runs to 0, healthy -> dead" in said
    # (the 'unverified' warning is not given as well)
    assert not [m for m in messages if "verified maximum" in m]


def test_a_stiff_resample_runs_to_0_in_the_hazard_not_seen():
    """The third resample of ``n_boot=40, random_state=2`` of the
    25-unit illness-death fixture: no move into or out of ill seen, 12
    healthy -> dead. The fit ran healthy -> dead to 1e-8 (the deaths
    explained through ill, left at once) and was labelled 'verified'."""
    d, _ = _illness_death(25, 13, q=(0.04, 0.08, 0.5))
    rows = _rows_of(d, _draws(25, 40, 2)[2])
    model, messages = _caught(
        lambda: fit(**rows, transitions=ID, dist=Exponential)
    )
    np.testing.assert_array_equal(observed_moves(model._panel), [0, 12, 0])
    assert model.maximum == "no finite maximum"
    assert model._joint.run_off == (1,)
    assert "healthy -> dead" in _no_maximum(messages)[0]


def test_a_well_posed_fit_is_untouched(monkeypatch):
    """Every hazard at an interior maximum: 'verified', nothing flagged,
    and the fit bit for bit what it is without the check."""
    d, _ = _illness_death(25, 13, q=(0.04, 0.08, 0.5))
    kw = dict(transitions=ID, dist=Exponential)
    model, messages = _caught(lambda: fit(**d, **kw))
    assert model.maximum == "not proven"
    assert model._joint.run_off == ()
    assert not _no_maximum(messages)
    monkeypatch.setattr(
        parametric_panel, "flag_run_off", lambda joint, *_: joint
    )
    plain, _ = _caught(lambda: fit(**d, **kw))
    np.testing.assert_array_equal(model._joint.est, plain._joint.est)
    np.testing.assert_array_equal(model._joint.cov, plain._joint.cov)
    assert model._joint.neg_ll == plain._joint.neg_ll


def _separating():
    """A -> C never seen, and a covariate that separates A -> B's moves:
    the units with it at 0 all move in the first gap, those with it at 1
    in the second."""
    tm = TransitionMatrix([("A", "B"), ("A", "C")])
    x, s, i = [], [], []
    for u in range(20):
        x += [0.0, 1.0, 2.0]
        s += ["A", "A", "B"] if u % 2 else ["A", "B", "B"]
        i += [u] * 3
    return dict(
        x=np.array(x), s=np.array(s, dtype=object), i=np.array(i),
        Z=np.repeat(np.arange(20) % 2, 3).astype(float),
        transitions=tm, model=ExponentialPH,
    )  # fmt: skip


def test_the_others_not_definite_are_said_as_well(monkeypatch):
    """Where the other transitions' conditional Hessian is not positive
    definite (their covariance is nan), the fit says so as well as naming
    the run-off. The branch is forced (the others' covariance nan), as no
    data make that Hessian indefinite on every build: on the separating
    data below its smallest eigenvalue is -2.4e-10 beside 19.2 (numpy
    2.5.3, scipy 1.18.1), a direction flat to rounding, whose sign can
    differ with the build."""
    from surpyval.multistate import _truncation

    monkeypatch.setattr(
        _truncation,
        "_conditional_cov",
        lambda joint, boundary, neg_ll: np.full((boundary.size,) * 2, np.nan),
    )
    with fit_anyway():  # (these data are refused otherwise)
        reg, messages = _caught(
            lambda: ParametricPanelMultiStateRegression.fit(**_separating())
        )
    assert reg.maximum == "no finite maximum"
    assert reg._joint.run_off == (1,)
    assert len(_no_maximum(messages)) == 1
    assert [m for m in messages if "positive definite" in m]


def test_the_not_definite_warning_agrees_with_the_covariance():
    """On the separating data (A -> B's coefficient running off with its
    scale, so the others' Hessian is singular up to rounding) the run-off
    is named once, and the fit warns that the Hessian is not positive
    definite exactly where the others' covariance is not finite: what
    holds on every build, whichever sign the rounding gives."""
    with fit_anyway():  # (these data are refused otherwise)
        reg, messages = _caught(
            lambda: ParametricPanelMultiStateRegression.fit(**_separating())
        )
    assert reg.maximum == "no finite maximum"
    assert reg._joint.run_off == (1,)
    assert len(_no_maximum(messages)) == 1
    said = any("positive definite" in m for m in messages)
    others = reg.covariance()[:2, :2]
    assert said == (not np.all(np.isfinite(others)))


def test_a_wald_bound_through_a_run_off_is_nan_and_said():
    """The occupation of B depends on A -> C's hazard, whose variance is
    nan when it runs to 0: the Wald bound is nan, with the warning that
    says so (it was the estimate at both ends)."""
    tm = TransitionMatrix([("A", "B"), ("A", "C")])
    x, s, i = [], [], []
    for u in range(20):
        x += [0.0, 1.0, 2.0]
        s += ["A", "A", "B"] if u % 2 else ["A", "B", "B"]
        i += [u] * 3
    model, _ = _caught(
        lambda: fit(
            x=np.array(x), s=np.array(s, dtype=object), i=np.array(i),
            transitions=tm, dist=Exponential,
        )
    )  # fmt: skip
    band, messages = _caught(lambda: model.cb([1.0], "B", s=0.0))
    assert np.all(np.isnan(band))
    assert any(
        "is undefined" in m and "nan is returned" in m for m in messages
    )


@pytest.mark.parametrize("dist", [Exponential, Weibull])
def test_the_bootstrap_of_a_run_off_fit_advises_only_what_works(dist):
    """A fit whose own hazard of A -> C runs to 0 has no Wald bound. An
    Exponential's likelihood-ratio set takes the hazard at 0, so its
    bootstrap's warning names method='lr' and not the Wald; a Weibull's
    is refused too, so the warning names neither and says to change the
    model as the fit's warning says (#1750). Its refits are kept at the
    limit (the model without A -> C). A fit with a finite maximum still
    names both."""
    from surpyval.multistate import _bounds
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    tm = TransitionMatrix([("A", "B"), ("A", "C")])
    x, s, i = [], [], []
    for u in range(20):
        x += [0.0, 1.0, 2.0]
        s += ["A", "A", "B"] if u % 2 else ["A", "B", "B"]
        i += [u] * 3
    d = dict(x=np.array(x), s=np.array(s, dtype=object), i=np.array(i))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit(**d, transitions=tm, dist=dist)
    assert model.maximum == "no finite maximum"
    assert _bounds.run_off(model) == (1,)
    lr = dist is Exponential
    assert (_bounds.no_lr_at_limit(model) is None) == lr
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(1.0, "B", method="bootstrap", n_boot=10, random_state=0)
    said = [
        str(w.message)
        for w in caught
        if isinstance(w.message, BootstrapRefitWarning)
    ]
    assert said
    assert all("method='wald'" not in m for m in said)
    assert any(("method='lr'" in m) == lr for m in said)
    if not lr:
        assert any(
            "change the model as its fit's warning says" in m for m in said
        )
    assert any("kept at the limit they ran to" in m for m in said)
    # The advice of a fit with a finite maximum names the bounds it has
    from types import SimpleNamespace

    verified = SimpleNamespace(maximum="verified")
    assert "method='lr' or method='wald'" in _bounds.refit_advice(verified)


def test_a_step_past_the_largest_number_does_not_stop_the_fit():
    """Four units, of which one moves: the scale of a law that ran off is
    next to the largest number, and a step for the others' standard errors
    went past it ("Params alpha, beta must be in bounds")."""
    x = [0.0, 1.38, 0.0, 0.3, 1.29, 0.0, 0.86, 0.0, 1.83]
    s = [0, 0, 0, 1, 1, 0, 0, 0, 0]
    i = [0, 0, 1, 1, 1, 2, 2, 3, 3]
    model, messages = _caught(
        lambda: ParametricPanelMultiState.fit(
            x, s, i=i, transitions=[(0, 1), (0, 2), (1, 2)], dist=Weibull
        )
    )
    assert model.maximum == "no finite maximum"
    assert _no_maximum(messages)


def test_a_step_to_no_likelihood_gives_no_standard_error():
    """At a step to either side for the Hessian the likelihood is 0: the
    parameter was taken as known exactly, and its standard error was about
    1e-154."""
    from surpyval.multistate._truncation import _conditional_cov

    class Joint:
        models = [Weibull.from_params([3.0, 1.5]) for _ in range(2)]
        est = np.array([3.0, 1.5, 3.0, 1.5])

    def neg_ll(models):
        alpha, beta = models[0].params
        far = abs(alpha - 3.0) > 1e-9
        return np.inf if far else float((alpha - 3) ** 2 + (beta - 1.5) ** 2)

    held = np.array([False, False, True, True])
    assert np.all(np.isnan(_conditional_cov(Joint, held, neg_ll)))


def test_the_hessian_past_what_a_law_can_be():
    """At the largest number itself, whatever a search's last digits: no
    standard error, for the shape beside that scale neither."""
    from surpyval.multistate._truncation import _conditional_cov

    class Joint:
        models = [
            Weibull.from_params([1.7e308, 0.002]),
            Weibull.from_params([3.0, 1.5]),
        ]
        est = np.array([1.7e308, 0.002, 3.0, 1.5])

    def neg_ll(models):
        at = np.concatenate([np.log(m.params) for m in models])
        return float(np.sum((at - np.log(Joint.est)) ** 2))

    held = np.array([False, False, True, True])
    with np.errstate(all="ignore"):
        cov = _conditional_cov(Joint, held, neg_ll)
    assert np.all(np.isnan(cov))


def test_a_run_off_whose_rates_are_lost_has_a_likelihood():
    """The end of a search in which 0 -> 2 ran off to alpha 1.7e301 and beta
    1.8e-28, where beta / alpha is 0 and the Weibull hazard's product not a
    number. Its cumulative hazard is 1 from the first moment on, so a grid can
    be planned there, and the fit goes on; it was refused as a law that is not
    defined."""
    i = [0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3]
    x = [0, 0.39, 0, 1.56, 1.88, 2.6, 0, 12.11, 12.55, 0, 0.16]
    s = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ParametricPanelMultiState.fit(
            x,
            s,
            i=i,
            transitions=[(0, 1), (1, 0), (0, 2), (1, 2)],
            dist=Exponential,
        )
    lik = fit._likelihood(fit._panel, [Weibull] * 4, "forward")
    laws = [
        Weibull.from_params(p)
        for p in (
            [5.9e-177, 0.014],
            [1.13e-29, 0.081],
            [1.694e301, 1.83e-28],
            [9.44e6, 1.97e19],
        )
    ]
    with np.errstate(all="ignore"):
        assert np.isnan(laws[2].hf(3e-20))
    lik.plan(laws)
    # (products of matrix exponentials over 20,000 steps, uniform in log
    # time, give 6.05: they take what jumps at 0 as one step)
    assert lik.neg_ll(laws) == pytest.approx(6.05, abs=0.05)


@pytest.mark.parametrize("regression", [None, WeibullPH, WeibullAFT])
def test_the_rates_a_weibull_law_lost(regression):
    """The rates that are not a number are beta / t times the cumulative
    hazard, and at 0 its limit; every other rate is the law's own."""
    t = np.array([0.0, 3e-20, 1.0, 5.0])
    law = Weibull.from_params([3.0, 1.5])
    Z = np.array([[0.0], [1.0], [1.0], [0.0]])
    if regression is None:
        rate, H = law.hf(t), law.Hf
        have = law
    else:
        x = Weibull.qf(np.linspace(0.05, 0.95, 12), 3.0, 1.5)
        z = (np.arange(12) % 2.0)[:, None]
        have = regression.fit(x=x, Z=z)
        rate, H = have.hf(t, Z), lambda at: have.Hf(at, Z[1:])
    assert _the_lost_rates(have, t, rate, None) is rate
    found = _the_lost_rates(
        have,
        t,
        np.full(4, np.nan),
        lambda k: H(t[k]),
    )
    np.testing.assert_allclose(found, rate, rtol=1e-12)


def test_another_law_not_defined_is_refused_as_before():
    """A law of the caller's own with no hazard at some times is refused by
    name; no rate is put in its place."""
    own = CustomDistribution(
        "Own",
        lambda x, a: np.where(x > 1, np.nan, a * x),
        parameter_names=["a"],
        bounds=((0, None),),
        support=(0, np.inf),
    )
    model = own.from_params([0.5])
    t = np.array([0.5, 2.0])
    rate = np.array([0.5, np.nan])
    assert _the_lost_rates(model, t, rate, None) is rate
    i = np.repeat(np.arange(6), 2)
    x = np.tile([0.0, 3.0], 6)
    s = np.tile([0, 1, 0, 0], 3)
    with pytest.raises(ValueError, match="not defined"):
        ParametricPanelMultiState.fit(
            x, s, i=i, transitions=[(0, 1)], dist=own
        )
