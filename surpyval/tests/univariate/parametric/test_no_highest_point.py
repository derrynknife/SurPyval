"""An offset fit and a mixture are "local maximum": their likelihood has no
highest point (``fitters.no_ceiling``). Everything else about the fit is as
it was, and nothing warns."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric import mixture_model, optimised_fit
from surpyval.univariate.parametric.fitters.no_ceiling import (
    _GATHER,
    _WITH_AN_OFFSET,
    _WITH_AN_OFFSET_FREE,
)
from surpyval.utils.no_maximum import fit_anyway

#: Ten lives from the first of them on, so that an offset can be any
#: distance below it that floating point has.
LIVES = np.array([0, 0.35, 0.85, 2.4, 2.72, 3.07, 3.37, 3.98, 4.62, 5.81])

#: Per family with an offset, its parameters on the way to a likelihood
#: without end, with the offset ``d`` below the first failure.
TOWARDS_THE_FIRST = {
    "Weibull": lambda d: (5.0, 0.5),
    "Gamma": lambda d: (0.5, 0.1),
    "LogLogistic": lambda d: (5.0, 0.5),
    "ExpoWeibull": lambda d: (5.0, 1.0, 0.5),
    "GeneralizedGamma": lambda d: (1.6, 2.0, 1.0),
    "GeneralizedF": lambda d: (1.6, 4.0, 1.0, 0.5),
    # The spread grows as the offset closes in
    "LogNormal": lambda d: (1.0, np.sqrt(-np.log(d))),
    # z = sqrt(x) - sqrt(d / x)
    "BirnbaumSaunders": lambda d: (d**-0.25, d**0.5),
}


@pytest.mark.parametrize("family", TOWARDS_THE_FIRST)
def test_with_an_offset_the_likelihood_grows_without_end(family):
    dist = getattr(surv, family)
    data = surv.SurpyvalData(LIVES)
    with np.errstate(all="ignore"):
        values = [
            -float(
                dist._neg_ll_func(
                    data, *TOWARDS_THE_FIRST[family](d), -d, 0.0, 1.0
                )
            )
            for d in (1e-40, 1e-80, 1e-160, 1e-280)
        ]
    assert np.all(np.diff(values) > 10), values
    # (no fit of ten such lives is above -10)
    assert values[-1] > 50


def test_every_family_listed_is_shown_to():
    listed = {name.rstrip("_") for name in _WITH_AN_OFFSET}
    listed |= {name.rstrip("_") for name in _WITH_AN_OFFSET_FREE}
    assert listed == set(TOWARDS_THE_FIRST)


#: Per family of a mixture, its parameters gathering at 1 as ``k`` grows.
GATHERED_AT_1 = {
    "Weibull": lambda k: (1.0, k),
    "Gamma": lambda k: (k, k),
    "LogNormal": lambda k: (0.0, 1 / k),
    "LogLogistic": lambda k: (1.0, k),
    "ExpoWeibull": lambda k: (1.0, k, 1.0),
    "GeneralizedGamma": lambda k: (0.0, 1 / k, 1.0),
    "GeneralizedF": lambda k: (0.0, 1 / k, 1.0, 0.5),
    "Normal": lambda k: (1.0, 1 / k),
    "Logistic": lambda k: (1.0, 1 / k),
    "Gumbel": lambda k: (1.0, 1 / k),
    "GumbelLEV": lambda k: (1.0, 1 / k),
    "Gompertz": lambda k: (k, k * np.exp(-k)),
    "BirnbaumSaunders": lambda k: (1 / k, 1.0),
    "InverseGaussian": lambda k: (1.0, k),
}


@pytest.mark.parametrize("family", GATHERED_AT_1)
def test_one_part_of_a_mixture_can_shrink_onto_a_failure(family):
    dist = getattr(surv, family)
    # (a Gompertz rate of 1e-300 and less is out of floating point)
    ks = (1e1, 1e2, 6e2) if family == "Gompertz" else (1e2, 1e5, 1e8)
    with np.errstate(all="ignore"):
        df = [
            float(
                np.ravel(dist.df(np.array([1.0]), *GATHERED_AT_1[family](k)))[
                    0
                ]
            )
            for k in ks
        ]
    # the density at the failure, which that part explains by itself,
    # grows without end; the others leave every other row what it had
    assert df[1] > 2 * df[0] and df[2] > 2 * df[1], df


def test_every_family_that_gathers_is_shown_to():
    shown = set(GATHERED_AT_1) | {"Beta", "Beta4", "Uniform"}
    assert {name.rstrip("_") for name in _GATHER} == shown


def _offset_fit(family="Weibull", **kwargs):
    shape = {"LogNormal": 0.6}.get(family, 2.2)
    rng = np.random.default_rng(20261225)
    if family == "LogNormal":
        x = 10 + np.exp(rng.normal(1.0, shape, 60))
    else:
        x = 10 + 4 * rng.weibull(shape, 60)
    return getattr(surv, family).fit(x, offset=True, **kwargs)


MIXED = [1.0, 1.1, 1.3, 1.2, 10, 12, 11, 15, 9, 14, 13, 8]


def _printed(model):
    """The printout, its line breaks taken as spaces."""
    return " ".join(repr(model).split())


def _state(model):
    return {
        "params": np.ravel(model.params).tolist(),
        "neg_ll": float(model.neg_ll()),
        "aic": float(model.aic()),
        "covariance": np.asarray(model.covariance()).tolist(),
    }


def _bounds(model, x, name):
    out = {}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for method in ("wald", "lr"):
            for label, ask in (
                ("sf", lambda: model.cb([x], on="sf", method=method)),
                ("param", lambda: model.param_cb(name, method=method)),
                ("quantile", lambda: model.quantile_cb([0.1], method=method)),
            ):
                out[method, label] = np.ravel(ask()).tolist()
    return out, [str(w.message) for w in said]


@pytest.mark.parametrize("family", ["Weibull", "LogNormal", "LogLogistic"])
def test_an_offset_fit_is_as_it_was_but_for_the_word(family, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _offset_fit(family)
    assert model.maximum == "local maximum"
    assert model.maximum_gap is None
    monkeypatch.setattr(
        optimised_fit, "offset_has_no_ceiling", lambda *args: False
    )
    before = _offset_fit(family)
    assert before.maximum == "not proven"
    assert _state(model) == _state(before)
    name = model.dist.parameter_names[0]
    now, then = (_bounds(m, 12.0, name) for m in (model, before))
    assert now == then
    # The one line of the printout is all that is said
    added = [
        line
        for line in repr(model).split("\n")
        if line not in repr(before).split("\n")
    ]
    text = " ".join(line.strip() for line in added)
    assert text == (
        "Maximum             : local. With an offset the likelihood has no "
        "highest point. These are the sensible estimates, and nothing is "
        'wrong with your data. how="MPS" has a highest point, where the '
        "data allow it."
    )


def test_a_bound_check_of_an_offset_fit_is_as_it_was(monkeypatch):
    checks = []
    for patched in (False, True):
        if patched:
            monkeypatch.setattr(
                optimised_fit, "offset_has_no_ceiling", lambda *args: False
            )
        model = _offset_fit()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            checks.append(str(model.bound_check(12.0, on="sf")))
    assert checks[0] == checks[1]


def test_a_mixture_is_as_it_was_but_for_the_word(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.MixtureModel.fit(MIXED, dist=surv.Weibull, m=2)
    assert model.maximum == "local maximum"
    monkeypatch.setattr(
        mixture_model, "mixture_has_no_ceiling", lambda *args: False
    )
    before = surv.MixtureModel.fit(MIXED, dist=surv.Weibull, m=2)
    assert before.maximum == "not proven"
    assert _state(model) == _state(before)
    assert np.array_equal(model.w, before.w)
    assert np.array_equal(model.cb([9.0], on="sf"), before.cb([9.0], on="sf"))
    added = [
        line
        for line in repr(model).split("\n")
        if line not in repr(before).split("\n")
    ]
    assert added[0].startswith("Maximum             : local. A mixture's")
    assert len(added) == 3


def test_how_mps_and_a_limited_share():
    """Maximum product of spacings is not offered with a limited share, so
    the printout does not name it there."""
    x = 10 + 4 * np.random.default_rng(3).weibull(2.2, 60)
    c = np.r_[np.zeros(48), np.ones(12)].astype(int)
    x = np.where(c == 1, 40.0, np.minimum(x, 39))
    model = surv.Weibull.fit(x, c=c, offset=True, lfp=True)
    assert model.maximum == "local maximum"
    assert "has no highest point" in _printed(model)
    assert "MPS" not in repr(model)
    assert surv.Weibull.fit(x[:48], offset=True, how="MPS").maximum == (
        "not applicable"
    )


@pytest.mark.parametrize(
    "fit",
    [
        # Families whose density at the origin is finite, or whose offset
        # has a best value inside
        lambda x: surv.Exponential.fit(x, offset=True),
        lambda x: surv.Rayleigh.fit(x, offset=True),
        lambda x: surv.Gompertz.fit(x, offset=True),
        # The offset, or the shape that has to fall below 1, held
        lambda x: surv.Weibull.fit(x, offset=True, fixed={"gamma": 9.0}),
        lambda x: surv.Weibull.fit(x, offset=True, fixed={"beta": 2.0}),
        # A unit known to have failed before the first exact failure
        lambda x: surv.Weibull.fit(
            np.r_[x, x.min() - 0.1], c=np.r_[np.zeros(60), -1], offset=True
        ),
        # No failure whose time is known
        lambda x: surv.Weibull.fit(
            xl=np.floor(x), xr=np.floor(x) + 1, offset=True
        ),
        lambda x: surv.MixtureModel.fit(
            xl=np.floor(x), xr=np.floor(x) + 1, dist=surv.Weibull, m=2
        ),
        # A family that cannot gather at one time
        lambda x: surv.MixtureModel.fit(x, dist=surv.Exponential, m=2),
    ],
)
def test_the_fits_whose_likelihood_has_an_upper_limit_are_not(fit):
    x = 10 + 4 * np.random.default_rng(20261225).weibull(2.2, 60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit(x)
    assert model.maximum != "local maximum"
    assert "highest point" not in repr(model)


def test_a_unit_found_failed_by_the_first_failure_sets_no_limit():
    """Its chance falls more slowly than the density of that failure grows,
    for a shape near 0 (``proofs/offsets_mixtures``, Theorem 5)."""
    x = 10 + 4 * np.random.default_rng(20261225).weibull(2.2, 60)
    data = surv.SurpyvalData(np.r_[x, x.min()], c=np.r_[np.zeros(60), -1])
    beta = 0.01
    levels = [
        -surv.Weibull._neg_ll_func(
            data, np.exp(1 / beta), beta, x.min() - v, 0.0, 1.0
        )
        for v in 10.0 ** -np.arange(3, 15, 3)
    ]
    assert np.all(np.diff(levels) > 0)
    # (59 later failures and that one's log of 1 / v, less a hundredth each)
    assert np.diff(levels)[-1] == pytest.approx(3 * np.log(10) * 0.98, abs=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(data, offset=True)
    assert model.maximum == "local maximum"


def test_a_fit_that_warned_keeps_its_state():
    """An offset run onto the first failure has no maximum at all."""
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = surv.Weibull.fit(
            [1.0, 1.01, 1.02, 1.5, 3.0, 8.0, 20.0], offset=True
        )
    assert model.maximum == "no finite maximum"
    assert "highest point" not in repr(model)


def test_the_state_and_its_line_are_saved():
    for model in (
        _offset_fit(),
        surv.MixtureModel.fit(MIXED, dist=surv.Weibull, m=2),
    ):
        again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
        assert again.maximum == "local maximum"
        assert "has no highest point" in _printed(again)


@pytest.mark.parametrize(
    "family, fixed, expected",
    [
        ("Weibull", {"f0": 0.1}, "local maximum"),
        ("Weibull", {"lfp_p": 0.97}, "local maximum"),
        ("Exponential", {"f0": 0.1}, "not proven"),
        ("Exponential", {"lfp_p": 0.97}, "not proven"),
        # The shape held, the likelihood has a highest point
        ("Weibull", {"f0": 0.1, "beta": 2.0}, "not proven"),
        ("Weibull", {"lfp_p": 0.97, "beta": 2.0}, "not proven"),
        ("Weibull", {"gamma": 9.0, "f0": 0.1}, "not proven"),
    ],
)
def test_an_offset_fit_with_a_share_held(family, fixed, expected):
    # (a share's name is not one of the family's own parameters, and was a
    # KeyError)
    x = 10 + 4 * np.random.default_rng(20261227).weibull(2.2, 60)
    if "f0" in fixed:
        x, c, options = np.r_[0, 0, 0, x], None, {"zi": True}
    else:
        x, c, options = np.r_[x, 30, 30], [0] * 60 + [1, 1], {"lfp": True}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(surv, family).fit(
            x, c=c, offset=True, fixed=fixed, **options
        )
    assert model.maximum == expected
    assert model._no_highest_point is (expected == "local maximum")
    for name in {"f0", "lfp_p"} & set(fixed):
        assert getattr(model, name) == pytest.approx(fixed[name], rel=1e-12)


def test_a_file_without_the_key_still_loads():
    # The key only says why the maximum is local, so a file needs no newer
    # schema for it, and one without it loads to the same fit.
    mixture = surv.MixtureModel.fit(MIXED, dist=surv.Weibull, m=2)
    for model in (_offset_fit(), mixture):
        saved = model.to_dict()
        assert saved["schema"] == 1
        without = {k: v for k, v in saved.items() if k != "no_highest_point"}
        assert len(without) == len(saved) - 1
        again = surv.from_dict(without)
        assert again.maximum == "local maximum"
        assert np.array_equal(again.params, model.params)
        assert "has no highest point" not in _printed(again)


def test_fit_best_chooses_a_mixture_as_it_did(monkeypatch):
    x = np.r_[
        3 * np.random.default_rng(5).weibull(3, 40),
        20 + 6 * np.random.default_rng(6).weibull(3, 40),
    ]
    chosen = []
    for patched in (False, True):
        if patched:
            monkeypatch.setattr(
                mixture_model, "mixture_has_no_ceiling", lambda *args: False
            )
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model, table = surv.fit_best(
                x,
                include=[
                    surv.MixtureModel(surv.Weibull, 2),
                    "Weibull",
                    "Normal",
                ],
                return_table=True,
            )
        assert isinstance(model, surv.MixtureModel)
        chosen.append((table.to_csv(), [str(w.message) for w in said]))
    assert chosen[0] == chosen[1]


def _past_a_window(seed):
    """Lives past the start of a window at 10, exponential."""
    rng = np.random.default_rng([2043, seed])
    n = int(rng.integers(12, 60))
    return np.round(10.0 + rng.exponential(9, n), 3)


@pytest.mark.parametrize("seed", [7, 70, 87])
def test_a_peak_below_the_limit_of_the_offset_says_so(seed):
    # The peak beside the first failure is lower than what the family comes
    # to as the offset runs to minus infinity, a Logistic, and said
    # "verified" in silence. The Logistic is in turn at least as high as
    # its own limit inside the window, the exponential law from the
    # window's start, whose likelihood is a formula.
    x = _past_a_window(seed)
    with pytest.warns(UserWarning, match="A local maximum") as caught:
        model = surv.LogLogistic.fit(x, offset=True, tl=10.0)
    assert len(caught) == 1
    said = str(caught[0].message)
    assert "a Logistic, which no LogLogistic reaches" in said
    assert "surpyval.Logistic" in said
    assert model.maximum == "local maximum"
    assert "a simpler model" in repr(model)
    assert "sensible estimates" not in repr(model)
    exponential = x.size * (1 + np.log(np.mean(x - 10.0)))
    assert model.neg_ll() > exponential + 0.2


def test_a_peak_above_the_limit_of_the_offset_does_not():
    x = _past_a_window(70)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.LogNormal.fit(x, offset=True, tl=10.0)
        limit = surv.Normal.fit(x, tl=10.0)
    assert model.neg_ll() < limit.neg_ll() - 0.1
    assert model.maximum == "local maximum"
    assert "sensible estimates" in repr(model)
