"""``rescale_time(factor)``: a model on another clock (principle 6).

Every registered parametric distribution (with an offset, a
limited-failure population and zero inflation), mixture and point mass
either moves to a new clock or refuses, saying what to do instead:

- **identities**: the rescaled model's ``sf``, ``ff`` and ``Hf`` at
  ``t`` are the model's at ``factor * t``, its ``df`` and ``hf`` are
  ``factor`` times the model's there, and its ``qf`` is the model's over
  ``factor``, to 1e-13, for a duty cycle (0.37) and a change of unit
  (24); where a function is so steep that rounding the time alone moves
  it by more, to that (:func:`_tolerance`);
- **refit**: rescaling the fit by ``1 / K`` is the fit to the data
  multiplied by ``K`` (the ``units`` property's refit) -- its
  predictions, covariance, Wald bounds and log-likelihood, to the
  optimiser's tolerance (the case's ``rtol``);
- **saving**: the rescaled model round-trips through ``to_dict`` with
  its predictions and its new unit label;
- **refusals**: the distributions in :data:`REFUSED` raise a
  ``ValueError`` naming ``rescale_time``.

A new distribution of time declares how its parameters move
(``ParametricFitter._time_roles``); until it does, its case fails here,
unless it is listed in :data:`REFUSED` with the reason.
"""

import warnings

import numpy as np
import pytest

import surpyval
from surpyval.tests.conformance.checks import rescaled
from surpyval.tests.conformance.registry import (
    CASES,
    Q_PROBS,
    cases_for,
    fitted,
    predictions,
    refit,
    uni_exact_data,
)

K = 7.3  # as the units property: an awkward change of unit
FACTORS = (0.37, 24.0)  # a duty cycle, and hours to days
RTOL = 1e-13
#: The rounding allowed in the time and the parameters, in units in the
#: last place, where a function is steep (see :func:`_tolerance`).
ULPS = 4

#: The model classes that have ``rescale_time``.
CLASSES = frozenset(
    {
        "surpyval.Parametric",
        "surpyval.MixtureModel",
        "surpyval.NeverOccurs",
        "surpyval.InstantlyOccurs",
    }
)

_COUNTS = "a distribution of counts: a count has no unit of time"
#: The cases whose distribution refuses, and why.
REFUSED = {
    "Beta": "its support (0, 1) would move: it is a Beta4 on a new clock",
    "ConformanceGompertz": (
        "a CustomDistribution does not say which parameters are times"
    ),
    **dict.fromkeys(
        (
            "Poisson",
            "Geometric",
            "NegativeBinomial",
            "DiscreteWeibull",
            "BetaGeometric",
            "Discretize(Weibull)",
            "Binomial",
            "Bernoulli",
            "FixedEventProbability",
        ),
        _COUNTS,
    ),
}

_OURS = [c for c in CASES if c.model_class in CLASSES]
RESCALED = [pytest.param(c, id=c.name) for c in _OURS if c.name not in REFUSED]
REFUSING = [pytest.param(c, id=c.name) for c in _OURS if c.name in REFUSED]


def test_refused_cases_are_registered():
    names = {c.name for c in _OURS}
    assert set(REFUSED) <= names, set(REFUSED) - names


def _query(case):
    """The case's query and 20 points across it."""
    x = np.asarray(case.x, dtype=float).ravel()
    finite = x[np.isfinite(x)]
    grid = np.linspace(finite.min(), finite.max(), 20)
    return np.concatenate([x, grid])


def _tolerance(model, fname, t):
    """The relative tolerance of ``fname`` at each time ``t``.

    A rescale rounds the time and the parameters, by a few units in the
    last place. A function's relative error is then up to its condition
    number times that (the forward error bound, Higham 2002, section 1.6),
    whatever the implementation: for ``sf`` the condition number in ``t``
    is ``t h(t)``, for ``Hf`` ``t h / H`` and for ``ff`` ``t h S / F``,
    from the model's own functions, and ``df = h sf`` has that of ``sf``
    besides the hazard's. A Gumbel's ``sf`` is ``exp(-e^z)``: 3,100 where
    it is 1.3e-145. The tolerance is ``RTOL``, or ``ULPS`` such units times
    the condition number where that is more (above 113)."""
    if fname == "hf":
        return np.full(t.shape, RTOL)
    H, h = np.asarray(model.Hf(t), float), np.asarray(model.hf(t), float)
    condition = np.abs(t * h)
    if fname == "Hf":
        condition = condition / H
    elif fname == "ff":
        condition = condition / np.expm1(H)
    # (0 or infinite where the function is 0, 1 or infinite: exact there)
    condition = np.where(np.isfinite(condition), condition, 0.0)
    return np.maximum(RTOL, ULPS * np.finfo(float).eps * condition)


def _assert_close(got, want, rtol, err_msg):
    """``assert_allclose`` with a relative tolerance for each value."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    close = np.isclose(got, want, rtol=rtol, atol=0, equal_nan=True)
    assert close.all(), (
        f"{err_msg}: {got[~close]} against {want[~close]}, relative "
        f"tolerance {np.broadcast_to(rtol, close.shape)[~close]}"
    )


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("case", RESCALED)
def test_rescaled_functions_are_the_models_at_factor_t(case, factor):
    model = fitted(case)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        new = model.rescale_time(factor)
        t = _query(case)
        for fname in ("sf", "ff", "Hf", "df", "hf"):
            if fname not in case.functions:
                continue
            got = getattr(new, fname)(t / factor)
            want = getattr(model, fname)(t)
            if fname in ("df", "hf"):
                want = factor * np.asarray(want)
            rtol = RTOL
            if "hf" in case.functions:
                rtol = _tolerance(model, fname, t)
            _assert_close(got, want, rtol, fname)
        if "qf" in case.functions:
            np.testing.assert_allclose(
                new.qf(Q_PROBS),
                np.asarray(model.qf(Q_PROBS)) / factor,
                rtol=RTOL,
                atol=0,
                err_msg="qf",
            )
    if case.model_class != "surpyval.Parametric":
        return
    assert new.dist is model.dist or new.dist.name == model.dist.name
    assert new.extras.keys() == model.extras.keys()
    for key in ("lfp_p", "f0"):
        assert new.extras.get(key) == model.extras.get(key)


def test_issue_1676_a_steep_survival_is_held_to_its_own_rounding():
    """A Gumbel fitted to data stopped at the 10th failure: its survival
    at t = 25 is 1.3e-145, where the rounding of the time alone moves it
    by more than 1e-13. An error of 1e-13 in the scale is seen there all
    the same."""
    data = uni_exact_data()
    x = np.sort(np.repeat(data["x"], data["n"]))
    c = (np.arange(x.size) >= 10).astype(int)
    model = surpyval.Gumbel.fit(np.minimum(x, x[9]), c)
    t = np.array([5.0, 17.0, 25.0])
    rtol = _tolerance(model, "sf", t)
    assert model.sf(25.0) < 1e-140
    assert rtol[0] == RTOL and 1e-12 < rtol[2] < 1e-11
    for factor in FACTORS:
        new = model.rescale_time(factor)
        _assert_close(new.sf(t / factor), model.sf(t), rtol, "sf")
        off = new.with_params(np.array(new.params) * [1, 1 + 1e-13])
        with pytest.raises(AssertionError):
            _assert_close(off.sf(t / factor), model.sf(t), rtol, "sf")


def _refit_cases():
    return cases_for(
        "units",
        where=lambda c: c.model_class
        in {"surpyval.Parametric", "surpyval.MixtureModel"}
        and c.name not in REFUSED,
    )


@pytest.mark.parametrize("case", _refit_cases())
def test_rescaled_fit_is_the_fit_in_the_new_unit(case):
    model = fitted(case)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        new = model.rescale_time(1 / K)
        ref = refit(case, rescaled(case, case.data(), K))
        x = np.asarray(case.x, dtype=float) * K
        got = predictions(case, new, x=x)
        want = predictions(case, ref, x=x)
    for key in want:
        np.testing.assert_allclose(
            got[key],
            want[key],
            rtol=case.rtol,
            atol=case.rtol * 1e-2,
            err_msg=key,
        )
    assert new.maximum == ref.maximum
    _same_covariance(case, new, ref)
    _same_likelihood(case, new, ref)


def _same_covariance(case, new, ref):
    try:
        want = np.asarray(ref.covariance(), dtype=float)
    except ValueError:
        with pytest.raises(ValueError):
            new.covariance()
        return
    got = np.asarray(new.covariance(), dtype=float)
    scale = np.max(np.abs(want))
    np.testing.assert_allclose(
        got,
        want,
        rtol=case.rtol,
        atol=case.rtol * scale,
        err_msg="covariance",
    )
    if case.model_class == "surpyval.Parametric":
        x = np.asarray(case.x, dtype=float) * K
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_allclose(
                new.cb(x, on="sf"),
                ref.cb(x, on="sf"),
                rtol=case.rtol,
                atol=case.rtol * 1e-2,
                err_msg="cb",
            )


def _same_likelihood(case, new, ref):
    try:
        want = ref.neg_ll()
    except ValueError:
        return
    np.testing.assert_allclose(
        new.neg_ll(),
        want,
        rtol=case.rtol,
        atol=case.rtol,
        err_msg="neg_ll",
    )


@pytest.mark.parametrize("case", RESCALED)
def test_rescaled_model_saves_and_loads(case):
    model = fitted(case)
    if not hasattr(model, "to_dict") or not hasattr(model, "unit"):
        pytest.skip(f"{case.name}: the class itself is the model")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        new = model.rescale_time(24.0, unit="days")
        back = surpyval.from_dict(new.to_dict())
        got = predictions(case, back)
        want = predictions(case, new)
    assert back.unit == new.unit == "days"
    for key in want:
        np.testing.assert_allclose(
            got[key], want[key], rtol=1e-14, atol=0, err_msg=key
        )


@pytest.mark.parametrize("case", REFUSING)
def test_refused_distributions_say_so(case):
    model = fitted(case)
    with pytest.raises(ValueError, match="rescale_time"):
        model.rescale_time(2.0)
