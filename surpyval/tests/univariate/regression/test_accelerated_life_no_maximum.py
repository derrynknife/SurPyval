"""Accelerated life data proven to have no maximum are refused before the
search (``refuse_no_maximum_life`` in ``regression/_no_maximum.py``).

The proof is the regressions', with the life model's terms for covariates.
Here every small sample is compared with the edges of the cone of
directions, found one by one in whole numbers; and the refusals with the
likelihood itself.
"""

import itertools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import AcceleratedLife, life_models
from surpyval.univariate.regression._no_maximum import (
    Answer,
    refuse_no_maximum_life,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)
from surpyval.utils.surpyval_data import SurpyvalData

E = float(np.e)


@pytest.fixture(autouse=True)
def no_word_of_kelvin():
    """The stresses here are small whole numbers, which some life models
    take for degrees Celsius (#654)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*200 K.*")
        yield


def _verified(fitter, *args, **kwargs):
    """The fit, which reaches a maximum and says nothing else."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*200 K.*")
        model = fitter.fit(*args, **kwargs)
    assert model.maximum in PASSED_CHECKS
    return model


def _every_life_model():
    found = {}
    for name in life_models.__all__:
        model = getattr(life_models, name)
        if isinstance(model, life_models.LifeModel):
            found[name] = model
    return found


@pytest.mark.parametrize("name", sorted(_every_life_model()))
def test_a_life_models_linear_form_is_its_life(name):
    rng = np.random.default_rng(0)
    several = name in (
        "DualPower",
        "DualExponential",
        "PowerExponential",
        "GeneralLogLinear",
        "GeneralLinear",
    )
    life = _every_life_model()[name].resolve(1 + several)
    form = life._linear_form()
    Z = rng.uniform(1.0, 4.0, (6, 1 + several))
    names = list(life.phi_param_map)
    given = dict(zip(names, rng.uniform(0.5, 1.5, len(names))))
    assert set(names) == {form.constant, *(key for key, _ in form.terms)}
    lives = np.ravel(life.phi(Z, *given.values()))
    left = np.log(lives) if form.of_log else lives
    left = left - form.power * np.log(Z[:, 0])
    make = {
        "log": np.log,
        "inverse": lambda s: 1.0 / s,
        "as it is": lambda s: s,
    }
    columns = [make[how](Z[:, j]) for j, (_, how) in enumerate(form.terms)]
    X = np.column_stack([np.ones(6), *columns])
    found = np.linalg.lstsq(X, left, rcond=None)[0]
    np.testing.assert_allclose(X @ found, left, rtol=1e-12)
    np.testing.assert_allclose(
        np.abs(found[1:]), [given[key] for key, _ in form.terms], rtol=1e-10
    )


# -- every small sample -------------------------------------------------------

#: The law and life model, the ages, and what a row of an age and a stress is
#: in ``z``: the numbers that multiply the spread and the stress's parameter.
#: Ages and stresses are powers of 2, so that these are whole numbers.
_CASES = {
    "Power": ("Weibull", (0, 1, 2), lambda y, s: (y, s)),
    "InversePower": ("LogNormal", (0, 1, 2), lambda y, s: (y, s)),
    "Exponential": ("Weibull", (0, 1, 2), lambda y, s: (y, 4 >> s)),
    "Eyring": ("LogNormal", (0, 1, 2), lambda y, s: (y + s, 4 >> s)),
    "InverseEyring": ("Weibull", (0, 1, 2), lambda y, s: (y - s, 4 >> s)),
    "Linear": ("Normal", (0, 1, 2), lambda y, s: (2**y, 2**s)),
}


def _has_a_direction(sample, column):
    """Whether some direction leaves each row where it may be and moves one
    (or tightens the law around an exact failure). If any does, one that two
    of the constraints hold still does: an edge of the cone."""
    still, down = [], []
    for (code, low, high), s in sample:
        if code == 0:
            still.append((1, *column(low, s)))
            continue
        if low is not None:
            down.append((1, *column(low, s)))
        if high is not None:
            down.append(tuple(-v for v in (1, *column(high, s))))
    every = [*still, *down, (0, 1, 0)]
    for p, q in itertools.combinations(every, 2):
        d = np.cross(p, q)
        for way in (d, -d):
            if not way.any() or way[1] < 0:
                continue
            moves = [int(np.dot(row, way)) for row in down]
            if any(np.dot(row, way) for row in still) or max(moves + [0]) > 0:
                continue
            if any(moves) or (still and way[1] > 0):
                return True
    return False


@pytest.mark.parametrize("name", _CASES)
def test_small_samples_are_refused_rightly(name):
    # One in seven of the 8,436 samples of three rows
    law, ages, column = _CASES[name]
    kinds = [(0, a, a) for a in ages] + [(1, a, None) for a in ages]
    kinds += [(-1, None, a) for a in ages]
    kinds += [(2, 0, 1), (2, 1, 2), (2, 0, 2)]
    rows = [(kind, s) for kind in kinds for s in (0, 1, 2)]
    fitter = AcceleratedLife(getattr(sp, law), getattr(life_models, name))
    refused = exist = 0
    for sample in itertools.islice(
        itertools.combinations_with_replacement(rows, 3), 0, None, 7
    ):
        stress = np.array([2.0**s for _, s in sample])
        if np.ptp(stress) == 0:
            continue
        code = np.array([kind[0] for kind, _ in sample])
        low = [h if lo is None else lo for (_, lo, h), _ in sample]
        high = [lo if h is None else h for (_, lo, h), _ in sample]
        x = 2.0 ** np.array([low, high]).T
        data = SurpyvalData(
            x if np.any(code == 2) else x[:, 0], code, group_and_sort=False
        )
        data.add_covariates(stress[:, None])
        none = _has_a_direction(sample, column)
        once = np.all((code == 1) | (code == -1))
        try:
            answer = refuse_no_maximum_life(fitter, data, dict(fitter.fixed))
        except NoFiniteMaximumError as error:
            # (units looked at once can have a flat law for their best)
            flat = "looked at" in str(error)
            assert flat if not none else not flat, sample
            assert once or not flat
            refused += 1
        else:
            assert not none, sample
            exist += answer.exists
    assert refused > 300 and exist > 100


# -- by hand ------------------------------------------------------------------


@pytest.mark.parametrize("law", ["Weibull", "LogNormal"])
def test_the_eyring_models_have_a_term_with_no_parameter(law):
    # The life falls as one over the stress beside the exponential: lives of
    # 8, 4 and 2 at stresses of 1, 2 and 4 are one of its curves, and those
    # that are a line of the log age in 1 / stress are not
    fitter = AcceleratedLife(getattr(sp, law), life_models.Eyring)
    stress = [1.0, 2.0, 4.0]
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        fitter.fit([8, 4, 2], Z=stress)
    model = _verified(fitter, [E, E**0.5, E**0.25], Z=stress)
    if law == "Weibull":
        assert model.params[1] == pytest.approx(13.84, abs=5e-3)
        assert -model.neg_ll() == pytest.approx(1.1074, abs=5e-5)
    fitter = AcceleratedLife(getattr(sp, law), life_models.InverseEyring)
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        fitter.fit([1, 2, 4], Z=stress)
    _verified(fitter, [E, E**0.5, E**0.25], Z=stress)


@pytest.mark.parametrize("name", ["Power", "InversePower"])
def test_a_power_law_through_every_failure(name):
    fitter = AcceleratedLife(sp.Weibull, getattr(life_models, name))
    stress = [1.0, 2.0, 4.0]
    with pytest.raises(NoFiniteMaximumError, match="the stresses and one law"):
        fitter.fit([8, 4, 2], Z=stress)
    _verified(fitter, [8, 4, 2.1], Z=stress)
    # with the shape given, as the message says
    _verified(fitter, [8, 4, 2], Z=stress, fixed={"beta": 2.0})


ONE_STRESS = {
    "x": [8.0, 4.0, 5.0, 10.0, 10.0],
    "c": [0, 0, 0, 1, 1],
    "Z": [400.0, 400.0, 400.0, 350.0, 300.0],
}


@pytest.mark.parametrize(
    "law",
    ["Weibull", "LogNormal", "Exponential", "Gamma", "Normal", "Logistic"]
    + ["Gumbel"],
)
@pytest.mark.parametrize(
    "life, runs",
    [("Power", "n"), ("Exponential", "a"), ("Eyring", "a"), ("Linear", "b")],
)
def test_failures_at_one_stress_alone(law, life, runs):
    fitter = AcceleratedLife(getattr(sp, law), getattr(life_models, life))
    above_0 = ("Weibull", "LogNormal", "Exponential", "Gamma")
    if life == "Linear" and law in above_0:
        # a life that has to stay above 0 at every stress: nothing is
        # proven, and the fit runs
        data = SurpyvalData(ONE_STRESS["x"], ONE_STRESS["c"])
        data.add_covariates(np.array(ONE_STRESS["Z"])[:, None])
        held = dict(fitter.fixed)
        assert refuse_no_maximum_life(fitter, data, held) == Answer()
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*200 K.*")
        with pytest.raises(NoFiniteMaximumError) as info:
            fitter.fit(**ONE_STRESS)
    message = str(info.value)
    assert f"the life-model parameter '{runs}' grows without" in message
    assert "Test until units fail at another stress" in message
    # as the message says: the parameter given, or failures at another
    slope = {"Power": -1.0, "Exponential": 900.0, "Eyring": 900.0}
    given, start = {runs: slope.get(life, -0.01)}, None
    if life == "Power" and law in ("Normal", "Logistic"):
        # (the default start puts its lives too far off for these)
        start = [1.0, 2.0, 2400.0, -1.0]
    _verified(fitter, **ONE_STRESS, fixed=given, init=start)
    more = {**ONE_STRESS, "c": [0, 0, 0, 0, 1]}
    more["x"] = [8.0, 4.0, 5.0, 9.0, 12.0]
    _verified(fitter, **more)


def test_two_stresses_name_the_one_that_separates():
    x = [8.0, 4, 5, 10, 10, 3, 2, 10, 10]
    c = [0, 0, 0, 1, 1, 0, 0, 1, 1]
    Z = np.array(
        [[4, 1], [4, 1], [4, 2], [3, 1], [3, 2], [4, 2], [4, 1], [2, 1]]
        + [[2, 2]],
        dtype=float,
    )
    for life, runs in (
        ("DualPower", "m"),
        ("DualExponential", "a"),
        ("PowerExponential", "a"),
        ("GeneralLogLinear", "coef_0"),
    ):
        fitter = AcceleratedLife(sp.LogNormal, getattr(life_models, life))
        with pytest.raises(NoFiniteMaximumError, match=f" '{runs}' grows"):
            fitter.fit(x, Z=Z, c=c)


def test_the_likelihood_rises_all_the_way():
    # Along the parameter that is named, the life at the stress with the
    # failures held where it is
    fitter = AcceleratedLife(sp.Weibull, life_models.Power)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(**ONE_STRESS)
    for beta, life in ((1.5, 6.0), (3.0, 9.0)):
        values = [
            float(
                fitter.neg_ll(model.data, 1.0, beta, life * 400.0 ** (-n), n)
            )
            for n in (-0.5, -1.0, -2.0, -4.0, -8.0)
        ]
        assert np.all(np.diff(values) < 0)


def test_one_age_at_every_stress():
    # One life at every stress and a law that tightens on it...
    stress = [1.0, 2.0, 3.0, 3.0]
    for life in ("Power", "Exponential", "GeneralLogLinear", "Linear"):
        fitter = AcceleratedLife(sp.Weibull, getattr(life_models, life))
        with pytest.raises(NoFiniteMaximumError):
            fitter.fit([5, 5, 5, 5], Z=stress)
    # ...which the Eyring model, whose life falls as 1 / stress whatever
    # its parameters, does not have: it was refused for its start
    fitter = AcceleratedLife(sp.Weibull, life_models.Eyring)
    _verified(fitter, [5, 5, 5, 5], Z=stress)


def test_a_normal_law_around_a_power_of_the_stress():
    # Its life is above 0, and the law tightens where it is every unit's own
    # age: 8, 4 and 2 at stresses of 1, 2 and 4
    fitter = AcceleratedLife(sp.Normal, life_models.Power)
    stress = np.array([[1.0], [2.0], [4.0], [4.0]])

    def answer(x, c):
        data = SurpyvalData(np.array(x), np.array(c), group_and_sort=False)
        data.add_covariates(stress)
        return refuse_no_maximum_life(fitter, data, dict(fitter.fixed))

    exact = [[8.0, 8.0], [4.0, 4.0], [2.0, 2.0]]
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        answer([*exact, [1.0, 1.0]], [0, 0, 0, 1])
    # not known to have been running at an age above 0: the logs say
    # nothing of it, and the fit decides
    assert answer([*exact, [-1.0, 3.0]], [0, 0, 0, 2]) == Answer()


def test_a_life_model_of_ones_own_is_left_to_the_fit():
    class Mine(type(life_models.Power)):
        """A power law with a floor: no sum of terms."""

        def phi(self, Z, *params):
            return 7.0 + super().phi(Z, *params)

    fitter = AcceleratedLife(sp.Weibull, Mine())
    data = SurpyvalData(ONE_STRESS["x"], ONE_STRESS["c"])
    data.add_covariates(np.array(ONE_STRESS["Z"])[:, None])
    assert refuse_no_maximum_life(fitter, data, dict(fitter.fixed)) == Answer()


def test_a_bootstrap_and_a_caller_that_reads_maximum_are_given_the_model():
    fitter = AcceleratedLife(sp.Weibull, life_models.Power)
    with quiet_maximum_warnings():
        model = fitter.fit(**ONE_STRESS)
    assert model.maximum == "no finite maximum"
    # A bootstrap's resamples with failures at one stress alone are kept
    more = {**ONE_STRESS, "c": [0, 0, 0, 0, 1]}
    more["x"] = [8.0, 4.0, 5.0, 9.0, 12.0]
    model = fitter.fit(**more)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low, high = model.param_cb(
            "beta", method="bootstrap", n_boot=20, random_state=1
        )
    assert 0 < low < high
    assert not any("could not be fitted" in str(w.message) for w in caught)


# -- what is worked out from such a model -------------------------------------


def test_a_common_shape_is_tested_without_the_stress_with_no_failure():
    # Nothing failed at the lowest of three stresses, as is usual of a life
    # test: the fit has a maximum, and the test leaves that stress out
    rng = np.random.default_rng(2)
    stress = np.repeat([350.0, 375.0, 400.0], 12)
    life = 10.0 * np.exp(6000 / stress - 6000 / 400)
    x = life * rng.weibull(2.0, stress.size)
    x[stress == 350.0] = 15.0
    c = (stress == 350.0).astype(int)
    fitter = AcceleratedLife(sp.Weibull, life_models.Arrhenius)
    model = _verified(fitter, x, Z=stress, c=c)
    with pytest.warns(UserWarning, match="left out 1 stress"):
        found = model.common_shape_test()
    failed = c == 0
    alone = _verified(fitter, x[failed], Z=stress[failed])
    without = alone.common_shape_test()
    assert found["left_out"] == {(350.0,): 0}
    assert found["statistic"] == pytest.approx(without["statistic"], abs=1e-9)
    # with one stress left there is no test, nor a fit to make it from
    c = (stress < 400.0).astype(int)
    with pytest.raises(NoFiniteMaximumError, match="'a' grows"):
        fitter.fit(x, Z=stress, c=c)


def test_the_start_says_nothing_of_its_own():
    """The search starts from the law fitted without the stresses, whose
    warnings are of another fit: "no finite maximum", of data on which the
    shape held is just what settles it, and few effective units, twice."""
    windows = {
        "x": [[1, 2]] * 2 + [[2, 2]] * 3 + [[1, 2]] * 3 + [[2, 2]] * 2,
        "c": [2, 2, 1, 1, 1, 2, 2, 2, 1, 1],
        "tl": [1] * 10,
        "Z": [1.0] * 5 + [2.0] * 5,
    }
    fitter = AcceleratedLife(sp.Weibull, life_models.Power)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = fitter.fit(**windows, fixed={"beta": 2.0})
    # the shares of the two groups, 2 of 5 and 3 of 5
    shares = -2 * (2 * np.log(0.4) + 3 * np.log(0.6))
    assert model.neg_ll() == pytest.approx(shares, abs=1e-6)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        fitter.fit(
            [5, 7, 9, 3, 4, 6, 2, 3, 3.5],
            np.repeat([1.0, 2.0, 3.0], 3),
            w=[5.0] + [1.0] * 8,
        )
    assert len(said) == 1 and "effective" in str(said[0].message)
