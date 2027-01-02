"""The covariance of a fit that is not at a maximum comes with the same
warning from every model (``utils.covariance_state``), and with the numbers
as they are."""

import copy
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import CrowAMSAA, PanelCountRegression

X = [3.1, 4.7, 5.2, 6.8, 7.7, 8.1, 9.4, 10.6]
Z = [[0.3], [-1.1], [0.6], [1.4], [-0.2], [-0.9], [0.1], [0.8]]

FITS = {
    "distribution": lambda: sp.Weibull.fit(X),
    "regression": lambda: sp.WeibullPH.fit(X, Z=Z),
    "Cox": lambda: sp.CoxPH.fit(X, Z=Z),
    "process": lambda: CrowAMSAA.fit(X),
    "spline": lambda: sp.RoystonParmar.fit(X),
}


def told(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return np.asarray(out, dtype=float), caught


@pytest.mark.parametrize("which", FITS)
@pytest.mark.parametrize("name", ["covariance", "standard_errors"])
def test_the_same_words_and_the_same_numbers(which, name):
    model = copy.copy(FITS[which]())
    want, caught = told(getattr(model, name))
    assert not caught
    for state in ("no finite maximum", "unverified"):
        model.maximum = state
        found, caught = told(getattr(model, name))
        np.testing.assert_array_equal(found, want)
        (said,) = caught
        text = str(said.message)
        assert f"is not at a maximum (model.maximum is {state!r})" in text
        assert "its standard errors mean little" in text
        assert said.filename == __file__


def test_a_table_that_reads_them_does_not_repeat_it():
    model = copy.copy(FITS["regression"]())
    model.maximum = "unverified"
    caught = told(lambda: model.summary().to_numpy(dtype=float))[1]
    assert not any("mean little" in str(w.message) for w in caught)


def _frailty_rows():
    """Six groups that differ (a variance above 0, and no nan with it)."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(6), 5)
    u = np.array([0.1, 0.3, 0.8, 1.5, 3.0, 6.0])[groups]
    x = np.round(10 * (rng.exponential(1, 30) / u) ** 0.7, 2) + 0.01
    return {"x": x, "groups": groups}


FRAILTY = {
    "frailty": lambda: sp.WeibullFrailty.fit(**_frailty_rows()),
    "mixed effects": lambda: sp.CoxMixedEffects.fit(
        **_frailty_rows(), Z=np.random.default_rng(4).normal(size=(30, 1))
    ),
    "competing risks": lambda: sp.CompetingRisksFrailty.fit(
        Z=None, e=["a", "b"] * 15, **_frailty_rows()
    ),
}


CAUSES = {
    "causes, Cox": lambda: sp.CompetingRisksProportionalHazards.fit(
        X, Z=Z, e=["a", "b"] * 4
    ),
    "one cause": lambda: sp.FineGray.fit(X, Z=Z, e=["a", "b"] * 4, event="a"),
}


@pytest.mark.parametrize("which", [*FRAILTY, *CAUSES])
def test_the_frailty_and_the_competing_risks_models_say_it_too(which):
    """Those of competing risks, whose covariance is called through
    ``value_method``, said nothing."""
    model = copy.copy({**FRAILTY, **CAUSES}[which]())
    names = [
        name
        for name in ("covariance", "standard_errors")
        if hasattr(type(model), name)
    ]
    assert "covariance" in names
    for name in names:
        want, caught = told(getattr(model, name))
        assert np.all(np.isfinite(want)) and not caught
        model.maximum, before = "unverified", model.maximum
        found, caught = told(getattr(model, name))
        model.maximum = before
        np.testing.assert_array_equal(found, want)
        assert len(caught) == 1
        assert "is not at a maximum" in str(caught[0].message)


#: Counting-process rows whose every unit enters late: a Gumbel with additive
#: hazards runs off to a constant hazard, and the curvature where the search
#: stops is not that of a maximum
#: (unit, from, to, code, two covariates)
RUNS_OFF = """
0 0 0.748 1 0 0
0 0.748 1.133 1 -0.1 1
0 1.133 1.713 1 -0.2 1
0 1.713 6.35 0 0.7 0
1 1.9041939290955925 2.8 1 -0.4 1
1 2.8 3.009 1 0.5 0
1 3.009 3.527 1 -0.6 1
1 3.527 5.65 1 -0.7 0
2 0 2.166 1 0.2 0
2 2.166 4.61 1 0.1 1
2 4.61 4.85 0 -1 1
3 0.41019906782833915 3.35 1 -0.1 0
4 0 11.625 1 -1.2 1
4 11.625 13.142 1 -0.3 0
4 13.142 16.408 1 -1.4 1
4 16.408 18.05 0 -0.5 0
5 0 9.83 1 -1.6 0
5 9.83 9.95 1 -0.7 1
6 0 2.198 1 -0.8 0
6 2.198 3.351 1 -1.9 1
6 3.351 3.733 1 -2 0
6 3.733 5.15 0 -1.1 1
7 0 0.012 1 -2.2 0
7 0.012 1.292 1 -1.3 0
7 1.292 2.25 0 -1.4 0
8 0 0.152 1 -1.5 1
8 0.152 0.241 1 -2.6 1
8 0.241 0.831 1 -1.7 0
8 0.831 1.15 1 -2.8 1
9 0 0.793 1 -1.9 1
9 0.793 0.944 1 0 1
9 0.944 1.15 0 0.9 1
10 0 2.12 1 0.8 1
10 2.12 2.15 0 -0.3 0
11 0 0.568 1 0.6 1
11 0.568 4.85 1 -0.5 1
12 18.376537398439634 43.75 0 0.4 1
13 0 1.02 1 0.3 0
13 1.02 6.65 0 0.2 0
14 0 18.35 0 -0.9 0
15 1.3341720504561614 2.422 1 -1 1
15 2.422 4.386 1 -1.1 1
15 4.386 5.052 1 -0.2 1
15 5.052 5.25 0 -0.3 0
16 0 2.512 1 -1.4 0
16 2.512 5.65 1 -1.5 1
17 0 2.235 1 -0.6 1
17 2.235 8.85 0 -1.7 0
18 0.08616482533931956 1.15 0 -0.8 1
19 1.3891146231928668 2.714 1 -1.9 0
19 2.714 5.31 1 -1 1
19 5.31 5.871 1 -1.1 1
19 5.871 6.95 0 -2.2 1
"""


def test_a_nan_of_a_variance_below_0_is_said_as_the_covariance_says_it():
    """Standard errors that are the roots of variances below 0 came without a
    word, where 0.36 had said that the fit is not at a maximum."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        i, xl, xr, c, *Z = np.loadtxt(RUNS_OFF.splitlines(), unpack=True)
        model = sp.AH(sp.Gumbel).fit_tvc(
            i=i, xl=xl, xr=xr, c=c.astype(int), Z=np.transpose(Z)
        )
    assert model.maximum == "no finite maximum"
    covariance, (first,) = told(model.covariance)
    errors, (second,) = told(model.standard_errors)
    assert str(second.message) == str(first.message)
    assert second.filename == __file__
    variances = np.diag(covariance)
    np.testing.assert_array_equal(np.isnan(errors), variances < 0)
    # (which of them are below 0 is a matter of the last digits)
    for read in (model.summary, lambda: repr(model)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read()
        assert not any("mean little" in str(w.message) for w in caught)


def test_a_variance_below_0_and_one_that_is_marked(monkeypatch):
    model = copy.copy(FITS["regression"]())
    matrix = np.array(model.covariance())

    def of(value):
        changed = matrix.copy()
        changed[-1, -1] = value
        monkeypatch.setattr(
            type(model), "_whole_covariance", lambda self: changed
        )
        return told(model.standard_errors)

    good, caught = of(matrix[-1, -1])
    assert np.all(good > 0) and not caught
    model.maximum = "unverified"
    errors, caught = of(-1.0)
    assert np.isnan(errors[-1]) and len(caught) == 1
    # (a covariance that has marked it has said why itself)
    errors, caught = of(np.nan)
    assert np.isnan(errors[-1]) and not caught


def _panel_counts():
    """Two equal columns: one coefficient has no standard error."""
    z = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1.0])
    return PanelCountRegression.fit(
        [2, 5, 9, 3, 8, 4, 6, 10, 3, 7, 6, 9],
        np.c_[z, z],
        [1, 0, 2, 1, 2, 0, 2, 1, 0, 1, 2, 1],
        i=[1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    )


def _intervals():
    z = np.tile([0.0, 1.0], 6)
    low = np.array([1.0, 2, 3, 1, 4, 2, 5, 3, 2, 6, 4, 1])
    return sp.IntervalCoxPH.fit(
        xl=low, xr=low + [2, 3, 1, 4, 2, 5, 3, 2, 4, 1, 3, 2], Z=np.c_[z, z]
    )


@pytest.mark.parametrize("fit", [_panel_counts, _intervals])
def test_a_bootstrap_is_not_made_again_for_its_nan(fit):
    """Nor is a covariance asked of a model that has none: the user's random
    numbers are where one bootstrap leaves them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = copy.copy(fit())
        ask = {"n_boot": 10}
        if fit is _intervals:
            ask["method"] = "bootstrap"
        left = []
        for state in ("not proven", "unverified"):
            model.maximum = state
            rng = np.random.default_rng(1)
            errors = model.standard_errors(random_state=rng, **ask)
            assert np.isnan(errors).any()
            left.append(rng.random())
    assert left[0] == left[1]
