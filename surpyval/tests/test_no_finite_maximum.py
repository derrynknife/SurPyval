"""Fits whose likelihood has no finite maximum say so (#392).

Each model here used to return, in silence, wherever its search gave up
on data whose likelihood keeps increasing towards a limit. Each now warns
once, at the caller's line, and still returns the model it reached; the
univariate fits refuse such data (a point mass at the edge of a
truncation window too). Every case is paired with an ordinary fit of the
same model that stays silent.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.degradation import (
    DestructiveDegradation,
    GammaProcess,
    WienerProcess,
)
from surpyval.multivariate import (
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    StudentT,
)
from surpyval.multivariate.parametric.copula.copula import (
    _perfect_dependence,
)
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)


def _caught(fit, *args, **kwargs):
    """``fit(*args, **kwargs)`` and every warning it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fit(*args, **kwargs)
    return out, caught


def _one_no_maximum(caught, *phrases):
    """Exactly one warning, the no-maximum one, at this file's line."""
    assert len(caught) == 1, [str(w.message)[:80] for w in caught]
    (w,) = caught
    assert w.category is UserWarning
    message = str(w.message)
    assert message.startswith("No finite maximum: "), message
    for phrase in phrases:
        assert phrase in message, message
    assert w.filename == __file__, w.filename


def _silent(caught):
    assert not caught, [str(w.message)[:80] for w in caught]


# ---------------------------------------------------------------------------
# Copulas: data at a Frechet bound
# ---------------------------------------------------------------------------
_U = (np.arange(1, 21) - 0.3) / 20.4
_X1 = 10.0 * (-np.log1p(-_U)) ** 0.5
_MARGINS = [sp.Weibull, sp.Weibull]


def _dependent():
    # Neighbours swapped: positively dependent, not perfectly
    x2 = 5.0 * (-np.log1p(-_U[np.arange(20) ^ 1])) ** (1 / 1.4)
    return np.column_stack([_X1, x2])


@pytest.mark.parametrize("copula", [Clayton, Gumbel, Frank, Gaussian])
def test_comonotone_data_warn(copula):
    # x2 = x1 / 2: Clayton returned theta 3.16e6, Frank 1.24e7, Gumbel
    # 105.5 (with a log-likelihood of inf, and 230 raw numpy overflow
    # warnings), Gaussian rho at its cap of 0.9999, all without a word.
    X = np.column_stack([_X1, _X1 / 2])
    # (Where rounding leaves the margins' probabilities exactly equal, the
    # fit refuses the data instead: ``fit_anyway`` gives the warning.)
    with fit_anyway():
        model, caught = _caught(copula.fit, X, margins=_MARGINS)
    _one_no_maximum(caught, "perfectly concordant", "comonotone")
    assert np.isfinite(model.params).all()


def test_the_joint_fit_warns_once_too():
    X = np.column_stack([_X1, _X1 / 2])
    _, caught = _caught(Clayton.fit, X, margins=_MARGINS, how="MLE")
    _one_no_maximum(caught, "Clayton", "theta grows without bound")


# A decreasing function that two Weibull margins map onto each other's upper
# tail: F(x) = 1 - F(y)
_COUNTER = 5.0 * (-np.log(-np.expm1(-((_X1 / 10.0) ** 2)))) ** 0.5
_KNOWN = [sp.Weibull.from_params([10, 2]), sp.Weibull.from_params([5, 2])]


@pytest.mark.parametrize("copula", [Frank, Gaussian])
def test_countermonotone_data_warn_where_the_family_reaches_them(copula):
    X = np.column_stack([_X1, _COUNTER])
    _, caught = _caught(copula.fit, X, margins=_KNOWN)
    _one_no_maximum(caught, "perfectly discordant", "countermonotone")


@pytest.mark.parametrize("copula", [Frank, Gaussian])
def test_a_curve_the_margins_do_not_follow_has_a_maximum(copula):
    # 100 - x1 is no Weibull where x1 is one: the likelihood has a maximum,
    # which says how nearly the fitted margins map one onto the other. It
    # was called "no finite maximum".
    X = np.column_stack([_X1, 100.0 - _X1])
    model, caught = _caught(copula.fit, X, margins=_MARGINS)
    assert len(caught) == 1, [str(w.message)[:80] for w in caught]
    assert "in opposite orders in every one" in str(caught[0].message)
    assert model.maximum in ("verified", "not proven")


def test_a_family_without_negative_dependence_is_not_told_about_it():
    # Clayton cannot reach the countermonotone copula; it goes to its
    # independence end, a valid copula: not told "no finite maximum", but
    # told once that the family cannot model the dependence (#663).
    X = np.column_stack([_X1, 100.0 - _X1])
    model, caught = _caught(Clayton.fit, X, margins=_MARGINS)
    assert len(caught) == 1, [str(w.message)[:80] for w in caught]
    message = str(caught[0].message)
    assert "No finite maximum" not in message
    assert "the bound of the family's range" in message
    assert model.maximum == "verified"


@pytest.mark.parametrize("copula", [Clayton, Gumbel, Frank, Gaussian])
def test_ordinary_copula_fits_are_silent(copula):
    _, caught = _caught(copula.fit, _dependent(), margins=_MARGINS)
    _silent(caught)


@pytest.mark.parametrize("copula", [Gaussian, StudentT])
@pytest.mark.parametrize("sign", [1, -1])
def test_541_perfectly_dependent_elliptical_fit_reaches_a_valid_rho(
    copula, sign
):
    # rho was clipped to +-0.9999 inside the formulas; the search now runs
    # it as far as a double goes, keeps it inside (-1, 1), and warns once.
    X = np.column_stack([_X1, _X1 / 2 if sign > 0 else _COUNTER])
    with fit_anyway():  # (as in test_comonotone_data_warn)
        model, caught = _caught(copula.fit, X, margins=_KNOWN)
    kind = "comonotone" if sign > 0 else "countermonotone"
    _one_no_maximum(caught, kind)
    rho = model.params[0]
    assert 0.998 < sign * rho < 1.0
    assert np.isfinite(model.copula.pdf(0.3, 0.4, *model.params))


@pytest.mark.parametrize("copula", [Gaussian, StudentT])
@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_541_rho_running_to_one_on_censored_data_warns(copula, how):
    # The second series is right censored below the comonotone value x1/2
    # in every row: the likelihood rises (to a plateau in floating point)
    # as rho tends to 1. No row is observed in both series, so the data
    # are not "perfectly dependent"; the fit stopped silently at 0.99999.
    X = np.column_stack([_X1, 0.4 * _X1])
    c = np.column_stack([np.zeros(20, int), np.ones(20, int)])
    margins = [sp.Weibull.from_params([10, 2]), sp.Weibull.from_params([5, 2])]
    if how == "IFM":
        # With the margins held it is proven, and refused
        with pytest.raises(NoFiniteMaximumError, match="rho tends to 1"):
            copula.fit(X, c=c, margins=margins, how=how)
    with fit_anyway():
        model, caught = _caught(copula.fit, X, c=c, margins=margins, how=how)
    _one_no_maximum(caught, "rho runs to 1", "comonotone")
    assert 0.999 < model.params[0] < 1.0


def test_perfect_dependence_is_decided_exactly():
    def sign(x, c=None):
        c = None if c is None else np.asarray(c)
        data = MultivariateSurpyvalData(np.asarray(x, float), c=c)
        return _perfect_dependence(data)[0]

    rising = [[1, 2], [2, 3], [3, 5]]
    assert sign(rising) == 1
    assert sign(rising[::-1]) == 1  # order of the rows is irrelevant
    assert sign([[1, 5], [2, 3], [3, 2]]) == -1
    # A repeated row is tied in both coordinates: still perfect
    assert sign(rising + [[2, 3]]) == 1
    # One discordant pair, or a tie in one coordinate only, is not
    assert sign([[1, 2], [2, 3], [3, 2.5]]) == 0
    assert sign([[1, 2], [2, 3], [2, 5]]) == 0
    # A censored row does not count; one distinct pair decides nothing
    assert sign(rising, c=[[0, 0], [0, 0], [0, 1]]) == 1
    assert sign([[1, 2], [1, 2]]) == 0


# ---------------------------------------------------------------------------
# Mixture: a component collapsed onto a point mass
# ---------------------------------------------------------------------------
_MIX = np.r_[np.linspace(2.0, 6.0, 10), np.linspace(20.0, 40.0, 10)]


def test_a_mixture_component_on_a_point_mass_warns():
    # 10 of 20 rows at 3.0: the first Weibull came back with beta 9100.
    model = sp.MixtureModel(dist=sp.Weibull, m=2)
    _, caught = _caught(model.fit, np.r_[np.full(10, 3.0), _MIX[10:]])
    _one_no_maximum(caught, "component 0", "point mass", "(3)")
    assert np.isfinite(model.params).all()


def test_an_ordinary_mixture_fit_is_silent():
    model = sp.MixtureModel(dist=sp.Weibull, m=2)
    _, caught = _caught(model.fit, _MIX)
    _silent(caught)


# ---------------------------------------------------------------------------
# Degradation: noise-free readings
# ---------------------------------------------------------------------------
_T = np.tile(np.arange(0.0, 110.0, 10.0), 5)
_UNIT = np.repeat(np.arange(5), 11)
_Z = np.repeat([1.0, 1.0, 2.0, 2.0, 3.0], 11)
_STEPS = 5.0 + 3.0 * np.sin(np.arange(50.0)).reshape(5, 10)
_NOISY = np.hstack([np.r_[0.0, np.cumsum(s)] for s in _STEPS])


def test_a_noise_free_gamma_process_warns():
    # y = 0.7 t but for the last digit of some readings
    model, caught = _caught(GammaProcess.fit, _T, 0.7 * _T, _UNIT, 100.0)
    _one_no_maximum(caught, "alpha", "noise-free", "0.7 per unit time")
    assert np.isfinite([model.alpha, model.beta]).all()


@pytest.mark.parametrize("Z", [None, _Z])
def test_exactly_noise_free_readings_of_a_gamma_process_are_refused(Z):
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        GammaProcess.fit(_T, 0.5 * _T, _UNIT, 100.0, Z=Z)


def test_a_noise_free_gamma_process_with_stress_warns():
    # On its stress clock: alpha 3.1e12, in silence
    y = 0.5 * np.exp(0.3 * _Z) * _T
    _, caught = _caught(GammaProcess.fit, _T, y, _UNIT, 100.0, Z=_Z)
    _one_no_maximum(caught, "on the fitted stress clock")


def test_a_gamma_process_from_a_data_frame_warns_at_the_caller():
    df = pd.DataFrame({"x": _T, "y": 0.7 * _T, "i": _UNIT})
    _, caught = _caught(GammaProcess.fit_from_df, df, threshold=100.0)
    _one_no_maximum(caught, "alpha")


@pytest.mark.parametrize("Z", [None, _Z])
def test_ordinary_gamma_process_fits_are_silent(Z):
    _, caught = _caught(GammaProcess.fit, _T, _NOISY, _UNIT, 100.0, Z=Z)
    _silent(caught)


def test_the_wiener_process_still_refuses_noise_free_readings():
    with pytest.raises(ValueError, match="noise-free"):
        WienerProcess.fit(_T, 0.5 * _T, _UNIT, threshold=100.0)


_AGES = np.repeat([10.0, 20.0, 30.0, 40.0], 5)


@pytest.mark.parametrize(
    "y, kwargs",
    [
        (np.exp(4.0 - 0.02 * _AGES), {}),  # sigma was 9.9e-16
        (np.exp(4.0 - 0.02 * _AGES), {"transform": "best"}),
        # (each reading one unit in the last place off the path)
        (
            np.nextafter(50.0 - 0.5 * _AGES, np.where(_AGES == 10, 99, 45)),
            {"distribution": "Normal"},
        ),
    ],
)
def test_noise_free_destructive_readings_warn(y, kwargs):
    model, caught = _caught(
        DestructiveDegradation.fit, _AGES, y, threshold=20.0, **kwargs
    )
    _one_no_maximum(caught, "sigma", "noise-free")
    assert np.isfinite(model.sigma)


def test_exactly_noise_free_destructive_readings_are_refused():
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        DestructiveDegradation.fit(
            _AGES, 50.0 - 0.5 * _AGES, threshold=20.0, distribution="Normal"
        )


def test_an_ordinary_destructive_fit_is_silent():
    y = np.exp(4.0 - 0.02 * _AGES + 0.1 * np.sin(np.arange(20.0)))
    _, caught = _caught(DestructiveDegradation.fit, _AGES, y, threshold=20.0)
    _silent(caught)


# ---------------------------------------------------------------------------
# BetaGeometric: the Geometric limit
# ---------------------------------------------------------------------------
_CYCLES = dict(
    x=np.array([1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 9]),
    c=np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
    n=np.array([1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1]),
)


def test_a_beta_geometric_fit_in_its_geometric_limit_warns():
    # a, b = 9.8e4, 3.5e5 in silence, and every bound nan
    model, caught = _caught(sp.BetaGeometric.fit, **_CYCLES)
    _one_no_maximum(caught, "Geometric limit", "use Geometric")
    assert np.isfinite(model.params).all()


def test_a_beta_geometric_fit_from_a_data_frame_warns_at_the_caller():
    df = pd.DataFrame(_CYCLES)
    _, caught = _caught(
        sp.BetaGeometric.fit_from_df, df, x_col="x", c_col="c", n_col="n"
    )
    _one_no_maximum(caught, "use Geometric")


def test_an_ordinary_beta_geometric_fit_is_silent():
    x = sp.BetaGeometric.random(200, 3.0, 5.0, random_state=0)
    model, caught = _caught(sp.BetaGeometric.fit, x)
    _silent(caught)
    np.testing.assert_allclose(model.params, [6.47, 11.79], rtol=1e-2)


# ---------------------------------------------------------------------------
# NegativeBinomial: the Poisson limit (#665)
# ---------------------------------------------------------------------------


def test_a_negative_binomial_fit_in_its_poisson_limit_warns():
    # Under-dispersed counts, with one unit still running, where no proof
    # refuses them
    x, c = [4, 5, 5, 6, 5, 4, 6], [0, 0, 0, 0, 0, 0, 1]
    model, caught = _caught(sp.NegativeBinomial.fit, x, c)
    _one_no_maximum(caught, "Poisson limit", "use Poisson on x - 1")
    assert model.maximum == "no finite maximum"
    shifted = sp.Poisson.fit(np.array(x) - 1.0, c)
    assert model.log_likelihood <= shifted.log_likelihood + 1e-8


def test_a_negative_binomial_of_complete_under_dispersed_counts_is_refused():
    # It ended at r = 299 "unverified", with the generic message, after
    # 2.9 s; then in its Poisson limit. That nothing beats the limit is
    # proven where every count is exact (#665)
    x = [4, 5, 5, 6, 5, 4, 6]
    with pytest.raises(NoFiniteMaximumError, match="Use Poisson on x - 1"):
        sp.NegativeBinomial.fit(x)
    # A fit made as a refit ends at the limit, and says so
    with quiet_maximum_warnings():
        model = sp.NegativeBinomial.fit(x)
    assert model.maximum == "no finite maximum"
    shifted = sp.Poisson.fit(np.array(x) - 1.0)
    assert model.log_likelihood <= shifted.log_likelihood + 1e-8


def test_an_ordinary_negative_binomial_fit_is_silent():
    x = sp.NegativeBinomial.random(200, 3.0, 0.4, random_state=0)
    model, caught = _caught(sp.NegativeBinomial.fit, x)
    _silent(caught)
    assert model.maximum in ("verified", "not proven")


# ---------------------------------------------------------------------------
# Univariate: a point mass at the edge of a truncation window is refused,
# as one inside every row's set already was (#462)
# ---------------------------------------------------------------------------
_EDGE = [
    # A failure at 1, observable only up to 1, one at 2 and one before 3:
    # a spike at 2 explains all three (the first through f(1) / F(1)).
    # Weibull returned beta 455.6 and Normal sigma 0.037, in silence.
    dict(x=[1.0, 2.0, 3.0], c=[0, 0, -1], tr=[1.0, np.inf, np.inf]),
    # Two failures at 2 and one in (3, 5] observed only after 3: a spike
    # at 2 leaves the third's conditional mass piled just above 3.
    # Weibull returned beta 86.5, and Normal sigma 7.7e-9 after 28 s.
    dict(
        x=[[2.0, 2.0], [2.0, 2.0], [3.0, 5.0]],
        c=[0, 0, 2],
        tl=[0.0, 0.0, 3.0],
    ),
]


@pytest.mark.parametrize("data", _EDGE)
@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal, sp.LogNormal])
def test_a_point_mass_at_a_truncation_edge_is_refused(dist, data):
    with pytest.raises(ValueError, match="no maximum"):
        dist.fit(**data)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal])
def test_a_set_short_of_its_window_edge_still_fits(dist):
    # As the second case above, but observed from 2.5: a spike at 2
    # leaves the third row's mass just above 2.5, outside (3, 5]
    data = dict(_EDGE[1], tl=[0.0, 0.0, 2.5])
    model, _ = _caught(dist.fit, **data)
    assert np.isfinite(model.params).all()


# ---------------------------------------------------------------------------
# Univariate: intervals that only meet at one time (abutting intervals)
# are refused, as a point mass is; truncated ones are fitted, and warn
# ---------------------------------------------------------------------------
_ABUTTING = [
    # (1, 3] and (3, 5]: a Normal returned sigma = 0.35 as a verified
    # maximum, a log-likelihood within 1e-8 of the spike's log(1/4)
    (dict(x=[[1.0, 3.0], [3.0, 5.0]], c=[2, 2]), 0.5),
    # with counts, and an interval around 3 (probability 1 in the limit)
    (
        dict(x=[[1.0, 3.0], [3.0, 5.0], [2.0, 4.0]], c=[2, 2, 2], n=[3, 7, 2]),
        0.3,
    ),
    # a left censored time and an interval starting there
    (dict(x=[[3.0, 3.0], [3.0, 5.0]], c=[-1, 2]), 0.5),
]
_FAMILIES = [sp.Weibull, sp.Normal, sp.LogNormal, sp.Gamma, sp.Gumbel]


@pytest.mark.parametrize("dist", _FAMILIES)
@pytest.mark.parametrize("data, share", _ABUTTING)
def test_abutting_intervals_are_refused(dist, data, share):
    # (they warned, and returned the point where the search stopped)
    says = f"ends at 3, starts there.*with {share:.3g} of its mass just below"
    with pytest.raises(NoFiniteMaximumError, match=says):
        dist.fit(**data)


@pytest.mark.parametrize("dist", _FAMILIES)
def test_abutting_intervals_that_are_truncated_warn(dist):
    # A window can lift a row's probability above what a spike at 3 gives,
    # so the fit is made, and held to the spike's likelihood: here the
    # window of the second row is so wide that it changes nothing
    data = dict(x=[[1.0, 3.0], [3.0, 5.0]], c=[2, 2], tl=[0.0, 1e-3])
    model, caught = _caught(dist.fit, **data)
    _one_no_maximum(caught, "abut", "flat ridge", "0.5 of its mass")
    assert model.maximum == "no finite maximum"
    # The likelihood is at (or a hair below) the spike's
    assert model.log_likelihood <= 2 * np.log(0.5) + 1e-6


@pytest.mark.parametrize("dist", _FAMILIES)
def test_abutting_intervals_whose_windows_lift_nothing_are_refused(dist):
    # The first row entered later than the second, so its chance is at most
    # that of (0, 3] from 0, and no law gives that and (3, 5] both more than
    # a half
    with pytest.raises(NoFiniteMaximumError, match="ends at 3, starts there"):
        dist.fit([[1.0, 3.0], [3.0, 5.0]], c=[2, 2], tl=[1e-3, 0.0])


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal, sp.LogNormal])
def test_an_exact_failure_where_intervals_abut_is_refused(dist):
    # Its density is unbounded in the limit (Normal sigma 5e-324 after
    # raw numpy warnings, the others "unverified")
    with pytest.raises(ValueError, match="no maximum"):
        dist.fit(x=[[1.0, 3.0], [3.0, 5.0], [3.0, 3.0]], c=[2, 2, 0])


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal, sp.LogNormal])
def test_abutting_intervals_with_one_more_still_fit_in_silence(dist):
    # (4, 7] does not reach 3: no time is reached by every interval
    model, caught = _caught(
        dist.fit, x=[[1.0, 3.0], [3.0, 5.0], [4.0, 7.0]], c=[2, 2, 2]
    )
    _silent(caught)
    assert model.maximum == "verified"


def test_a_one_parameter_family_has_a_maximum_on_abutting_intervals():
    # The Exponential cannot concentrate its mass: a genuine maximum
    model, caught = _caught(
        sp.Exponential.fit, x=[[1.0, 3.0], [3.0, 5.0]], c=[2, 2]
    )
    _silent(caught)
    assert model.maximum == "verified"


def test_a_truncated_fit_that_beats_the_spike_is_not_told():
    # Each interval is observed only inside its own window, which makes
    # each certain under any distribution: the likelihood is 1 (log 0) at
    # every point, above the spike's log(1/4), so no ridge to warn of
    data = dict(
        x=[[1.0, 3.0], [3.0, 5.0], [0.5, 6.0]],
        c=[2, 2, 2],
        tl=[1.0, 3.0, 0.0],
        tr=[3.0, 5.0, np.inf],
    )
    found = sp.Weibull._abutting_limit(sp.SurpyvalData(**data), False)
    assert found is None or found[3] < 0.0


#: Units that all entered late, and whose failures came early
LATE = dict(
    x=[5.0, 6.0, 7.0, 9.0, 12.0, 14.0],
    c=[0, 0, 0, 1, 1, 1],
    tl=[4.0, 4.5, 4.0, 4.0, 5.0, 4.2],
)


def test_a_refusal_of_late_units_says_what_can_be_done():
    with pytest.raises(NoFiniteMaximumError) as error:
        sp.Weibull.fit(**LATE)
    said = str(error.value)
    assert "watched from the start" in said and "fixed={'beta': ...}" in said
    assert said.endswith("another distribution, such as an Exponential.")
    assert sp.Exponential.fit(**LATE).maximum == "verified"


def _causes(dist):
    # ("b" fails as "a" is cut off, late enough for a maximum of its own)
    x, tl = np.array(LATE["x"]), LATE["tl"]
    e = ["a", "a", "a", "b", "b", "b"]
    return sp.ParametricCompetingRisks.fit(x, e, tl=tl, dist=dist)


def _transitions(dist):
    # Every unit is well from the start, and ill from its entry above
    x, tl, n = LATE["x"], LATE["tl"], len(LATE["x"])
    return sp.ParametricMultiState.fit(
        x=[*tl, *x],
        e=["ill"] * n + ["dead" if c == 0 else None for c in LATE["c"]],
        state=["well"] * n + ["ill"] * n,
        tl=[0.0] * n + tl,
        i=[*range(n)] * 2,
        dist=dist,
    )


@pytest.mark.parametrize(
    "fit, part, early, other",
    [
        (_causes, "cause 'a'", "a", "b"),
        (
            _transitions,
            "the transition ('ill', 'dead')",
            ("ill", "dead"),
            ("well", "ill"),
        ),
    ],
    ids=["competing risks", "multi-state"],
)
def test_a_refusal_in_a_part_of_a_model_names_it(fit, part, early, other):
    # A unit enters its second state late whatever is done, and these take
    # no fixed parameters: neither is the advice there
    with pytest.raises(NoFiniteMaximumError) as error:
        fit(sp.Weibull)
    said = str(error.value)
    assert said.startswith(f"In the fit of {part}: The Weibull likelihood")
    assert said.endswith(
        "out without end. Fit another distribution, such as an Exponential."
    )
    # and with another distribution there alone it is fitted
    model = fit({early: sp.Exponential, other: sp.Weibull})
    assert model.maximum != "no finite maximum"
