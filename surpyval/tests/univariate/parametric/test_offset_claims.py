"""What is proven of offsets and mixtures (``docs/proofs/
offsets_mixtures.rst``) is claimed only of a fit that has the likelihood of
the theorem."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric._mixture_proof import prove_mixture
from surpyval.univariate.parametric.fitters.offset_cells import _Corner
from surpyval.univariate.parametric.fitters.offset_formula import (
    formula_peak,
    peak_in_sight,
)
from surpyval.univariate.parametric.fitters.offset_proof import prove_offset
from surpyval.univariate.parametric.fitters.offset_verdict import (
    offset_verdict,
)
from surpyval.utils.enclosures import Iv
from surpyval.utils.no_maximum import fit_anyway

X = np.array([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35.0])
PAGE = "proofs/offsets_mixtures"


def _check(dist, x=X, **options):
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = dist.fit(x, offset=True, **options)
        return model, model.maximum_check()


@pytest.mark.parametrize("dist", [surv.Weibull, surv.Gamma, surv.LogNormal])
def test_a_peak_is_claimed_of_the_plain_fit(dist):
    _, check = _check(dist)
    best = "proven" if dist is surv.Weibull else "peak"
    assert check.status == best and check.maximum_exists is False
    assert check.exists_theorem == f"{PAGE}: Theorem 5"
    assert check.theorem in (
        "",
        f"{PAGE}: Theorems 8, 9, 10 and 11",
        f"{PAGE}: Theorems 8, 9, 10, 11 and 11a",
    )


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "LogNormal"])
@pytest.mark.parametrize("option", ["fixed", "lfp", "zi", "tl"])
def test_no_peak_is_claimed_with_another_option(name, option):
    dist, x = getattr(surv, name), X
    given = {option: True}
    if option == "fixed":
        given = {"fixed": {dist.parameter_names[1]: 2.0}}
    elif option == "tl":
        given = {"tl": np.full(X.size, 5.0)}
    elif option == "zi":
        x = np.r_[0.0, X]
    _, check = _check(dist, x, **given)
    if (name, option) == ("Weibull", "tl"):
        # (known: tests/.../test_offset_ranges_and_entry.py)
        assert "8a" in check.theorem
        return
    assert check.status != "peak"
    if option == "tl":
        # (that there is no highest point holds with windows too)
        assert check.maximum_exists is False
        assert check.theorem in ("", f"{PAGE}: Theorem 5")
        assert not check.exists_theorem
        return
    assert PAGE not in f"{check.theorem} {check.exists_theorem}"


def test_windows_and_other_rows_are_not_read_as_failures():
    windows = surv.SurpyvalData(X, tl=np.full(X.size, 5.0))
    ends = surv.SurpyvalData(X, tr=np.full(X.size, 50.0))
    running = surv.SurpyvalData(X, c=np.r_[np.zeros(10, int), 1])
    pairs = np.column_stack([X, X + 1])
    ranges = surv.SurpyvalData(pairs, c=np.full(X.size, 2))
    for data in (windows, ends, ranges):
        for name in ("LogNormal", "LogLogistic", "Gamma"):
            assert offset_verdict(getattr(surv, name), data) is None
    # (a Weibull's are known but where a window ends)
    assert offset_verdict(surv.Weibull, ends) is None
    assert offset_verdict(surv.Weibull, windows).least_shape == 1.0
    assert offset_verdict(surv.Weibull, ranges).bounded
    for data in (windows, ends, ranges, running):
        assert formula_peak(surv.Gamma, data) is None
        assert peak_in_sight(surv.Gamma, data) is None
        assert formula_peak(surv.InverseGaussian, data) is None
    for data in (windows, ends):
        assert prove_offset(surv.Rayleigh, data, 10.0, [10.0]) is None
        found = prove_mixture(surv.Exponential, data, [0.5, 0.5], [1, 0.1])
        assert found is None


def test_a_hazard_ratio_is_another_likelihood():
    data = surv.SurpyvalData(X)
    assert offset_verdict(surv.Gamma, data, 2.0) is None
    assert offset_verdict(surv.LogNormal, data, 0.5) is None
    for dist in (surv.Gamma, surv.InverseGaussian, surv.Rayleigh):
        model, check = _check(dist, hr=2.0)
        assert model.maximum != "verified" and model.maximum_gap is None
        assert PAGE not in f"{check.theorem} {check.exists_theorem}"


def test_a_law_is_known_by_its_class():
    """Not by the name that a user gives to one of their own."""

    def hazard(x, *p):
        return p[1] / p[0] ** p[1] * x ** (p[1] - 1.0) + 0.0

    def cumulative(x, *p):
        return (x / p[0]) ** p[1]

    own = surv.CustomDistribution(
        name="Gamma",
        fun=cumulative,
        parameter_names=["alpha", "beta"],
        bounds=[(0, None), (0, None)],
        support=(0, np.inf),
    )
    data = surv.SurpyvalData(X)
    assert offset_verdict(own, data) is None
    assert formula_peak(own, data) is None
    assert prove_mixture(own, data, [0.5, 0.5], [[1.0], [2.0]]) is None


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "InverseGaussian"])
def test_weights_are_read_as_the_fit_reads_them(name):
    """A fit with weights is that with counts in the same proportion."""
    dist = getattr(surv, name)
    n = np.arange(1, X.size + 1)
    by_weight, first = _check(dist, w=n / 3.0)
    by_count, second = _check(dist, n=n)
    assert first.status == second.status
    np.testing.assert_allclose(by_weight.params, by_count.params, rtol=1e-3)


def test_a_peak_in_sight_is_the_formulas():
    rng = np.random.default_rng(5)
    seen = 0
    for _ in range(30):
        x = 5 + rng.weibull(1.8, int(rng.integers(5, 40))) * 10
        data = surv.SurpyvalData(x)
        quick, whole = peak_in_sight(surv.Gamma, data), formula_peak(
            surv.Gamma, data
        )
        if quick is None:
            continue
        seen += 1
        assert whole is None or whole.peaks >= 1
        if whole is not None and whole.peaks == 1:
            assert quick[0] == pytest.approx(whole.gamma, abs=1e-6)
            np.testing.assert_allclose(quick[1], whole.params, rtol=1e-6)
    assert seen > 10


@pytest.mark.parametrize(
    "name, last, says, maximum",
    [
        # (whose peak is the best answer: this is shown to exist)
        (
            "InverseGaussian",
            7.000000001,
            "There is a best answer, and this fit stopped short of it",
            "unverified",
        ),
        # (which has a peak, and no best answer)
        ("Gamma", 7.000001, "stopped short of a peak", "no finite maximum"),
    ],
)
def test_a_search_that_ran_off_does_not_speak_against_the_data(
    name, last, says, maximum
):
    """The ages are skewed to the right, so there is a peak, far out."""
    x = [1, 2, 3, 4, 5, 6, last]
    with pytest.warns(UserWarning, match=says) as said:
        model = getattr(surv, name).fit(x, offset=True)
    assert "keeps increasing" not in str(said[0].message)
    assert model.maximum == maximum


def test_the_corners_range_of_an_age_just_below_the_last():
    """``e log(d + exp(-1 / e))`` is convex in ``e``: for a ``d`` a little
    below 1 it dips below its two ends."""
    d = np.array([0.0, 0.3, 0.99, 0.999366, 0.9999, 1.0])
    for last in (0.05, 0.12943, 1.0 / 7.0, 0.25):
        ages = _Corner.ages(Iv(d), np.array([0.0]), np.array([last]))
        for e in np.linspace(1e-3, last, 60):
            y = e * np.log(d[1:] + np.exp(-1.0 / e))
            assert np.all(ages.y.lo[0, 1:] <= y + 1e-16)
            assert np.all(y <= ages.y.hi[0, 1:] + 1e-16)


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "InverseGaussian"])
@pytest.mark.parametrize("code", [0, 1])
def test_an_age_at_infinity_is_not_read(name, code):
    data = surv.SurpyvalData([1.0, 2, 3, 4, np.inf], c=[0, 0, 0, 0, code])
    assert offset_verdict(getattr(surv, name), data) is None


@pytest.mark.parametrize("code", [0, 1])
def test_nor_is_one_in_a_mixture(code):
    data = surv.SurpyvalData([1.0, 2, 3, 40, np.inf], c=[0, 0, 0, 0, code])
    for name in ("Exponential", "Rayleigh", "Geometric"):
        found = prove_mixture(
            getattr(surv, name), data, [0.5, 0.5], [0.5, 0.05]
        )
        assert found is None


@pytest.mark.parametrize("dist", [surv.Exponential, surv.Rayleigh])
def test_the_theorems_of_a_concave_fit_with_an_offset_are_named(dist):
    x, c = [12, 15, 17, 18, 20, 21, 22, 25, 26, 30], [0] * 8 + [1] * 2
    check = dist.fit(x, c=c, offset=True).maximum_check()
    assert check and check.theorem == (
        "proofs/offsets_mixtures: Theorem 2; "
        "Proofs That a Fit Has a Solution: Theorems 5 and 6"
    )
    # (units found failed are in it for an Exponential alone)
    other = dist.fit(x, c=[*c[:-1], -1], offset=True).maximum_check()
    assert bool(other.theorem) == (dist is surv.Exponential)
