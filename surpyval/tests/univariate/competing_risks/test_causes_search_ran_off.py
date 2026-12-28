"""Joint fits of competing risks, some rows known only to a window, whose
search ran off without a proof that there is no maximum: the fit comes back,
with its warning, and is not refused; what is refused is refused soon."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.univariate.competing_risks.regression._interval_likelihood import (  # noqa: E501
    _above_its_start,
)
from surpyval.univariate.regression._fit_skeleton import (
    Centring,
    SearchVerdict,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import collecting_warnings

NONE = None

#: Eight units: with a scale of 0, cause a's line goes through its one failure
#: at a known age (37045) and its window, past every unit that outlived it.
#: The likelihood has no upper limit (the density there is infinite).
_THROUGH_ONE_AGE = {
    "x": [
        [1779.506356067226] * 2,
        [0.0, 10000.0],
        [50000.0, 60000.0],
        [28622.450120879847] * 2,
        [11635.824370748993] * 2,
        [6628.732843523554] * 2,
        [37045.403999271264] * 2,
        [0.0, 10000.0],
    ],
    "e": [NONE, "c", "a", NONE, "b", NONE, "a", "b"],
    "c": [1, 2, 2, 1, 0, 1, 0, 2],
    "Z": [[0.12], [-1.38], [-2.09], [1.01], [0.4], [-1.94], [-0.24], [-0.34]],
}


def test_a_regression_whose_search_ran_off_comes_back_with_its_warning():
    # Moved to Z = 0, a location beside a scale of 2e-15 has not every digit
    # of the likelihood: the fit was refused for that, or not, by the last
    # digits of where the search stopped.
    with collecting_warnings() as said:
        model = sp.ParametricCompetingRisksRegression.fit(
            **_THROUGH_ONE_AGE, model=sp.LogNormalAFT
        )
    assert model.maximum == "no finite maximum"
    words = [str(w.message) for w in said]
    assert len(words) == 1 and words[0].startswith("No finite maximum: ")
    assert "a: sigma" in words[0]
    assert "That is what the search saw, and it is not proven." in words[0]
    # Cause a's failures: almost none before 37,045 at its covariate, and
    # almost all after
    a = model.models["a"]
    assert a.sf([37000.0], [[-0.24]])[0] > 0.999
    assert a.sf([37100.0], [[-0.24]])[0] < 0.001


def test_the_likelihood_reported_is_the_one_at_the_parameters():
    # Cause c's law runs off, to a shape of 3e4 here, after the nodes of the
    # windows were set: neg_ll said 27.12, and 29.69 is right at the very
    # parameters reported.
    x = [[120.0, 130.0], [30.0, 40.0], [105.10496590751508] * 2]
    x += [[10.0, 20.0], [67.24104300959008] * 2, [90.0, 100.0]]
    x = 1000.0 * np.array(x)
    causes, Z = list("cbabac"), np.array([-1.4, 1.1, -0.95, 0.24, -0.04, 0.08])
    with collecting_warnings():
        model = sp.ParametricCompetingRisksRegression.fit(
            x, Z[:, None], causes, c=[2, 2, 0, 2, 0, 2], model=sp.WeibullAFT
        )
    assert model.maximum == "no finite maximum"
    total = 0.0
    for (low, high), cause, z in zip(x, causes, Z):
        # each law by its scale at this covariate and its shape
        laws = {
            k: (m.params[0] * np.exp(-m.params[2] * z), m.params[1])
            for k, m in model.models.items()
        }
        scale, shape = laws.pop(cause)

        def others(age, laws=laws):
            return np.exp(-sum((age / a) ** b for a, b in laws.values()))

        if low == high:
            H = (low / scale) ** shape
            chance = shape / low * H * np.exp(-H) * others(low)
        else:
            # over the chance to have failed from the cause by an age, which
            # is exact however steep its law is
            def integrand(u, others=others, scale=scale, shape=shape):
                return others(scale * (-np.log1p(-u)) ** (1 / shape))

            with np.errstate(over="ignore"):
                ends = -np.expm1(-((np.array([low, high]) / scale) ** shape))
                # (cut where another law is steep)
                ages = [
                    a * v ** (1 / b)
                    for a, b in laws.values()
                    for v in (1e-4, 0.1, 1.0, 3.0, 10.0, 40.0)
                ]
                cuts = -np.expm1(-((np.array(ages) / scale) ** shape))
            cuts = np.unique(np.clip([*ends, *cuts], *ends))
            chance = sum(
                quad(integrand, a, b, limit=200)[0]
                for a, b in zip(cuts, cuts[1:])
            )
        total -= np.log(chance)
    assert model.neg_ll() == pytest.approx(total, abs=1e-5)


def _finish(raw, **told):
    centring = Centring(
        np.array([0.5]), 2, lambda p, s: (p[0] + s, p[1]), (0,)
    )
    centring.raw = SimpleNamespace(c=np.array([0, 1]), t=None)
    return centring.finish(
        np.array([3.0, 1e-15, 0.2]),
        1.0,
        raw,
        ((None, None), (0, None), (None, None)),
        "LogNormal",
        [],
        ("sigma",),
        ("mu", "sigma"),
        **told,
    )


def test_a_run_off_is_given_where_its_caller_tells_of_it():
    # (the move to Z = 0 loses 0.5 of the log-likelihood)
    params, center, _ = _finish(lambda *p: 1.5, told=True)
    np.testing.assert_allclose(params, [3.1, 1e-15, 0.2])
    assert np.all(center == 0)
    with pytest.raises(NoFiniteMaximumError, match="the search found"):
        _finish(lambda *p: 1.5)
    # Not where there is no likelihood there, nor of a user's own model
    with pytest.raises(NoFiniteMaximumError, match="the search found"):
        _finish(lambda *p: np.inf, told=True)
    with pytest.raises(ValueError, match="the search found") as error:
        _finish(lambda *p: 1.5, told=True, ours=False)
    assert not isinstance(error.value, NoFiniteMaximumError)


@pytest.mark.parametrize("state", ["no finite maximum", "verified"])
def test_a_search_does_not_end_below_its_start(state):
    # A likelihood that is best at 1, searched from 2 to 9
    def objective(u):
        return float((u[0] - 1.0) ** 2)

    verdict = SearchVerdict(
        SimpleNamespace(x=np.array([-7.0]), fun=64.0), state, None, []
    )
    asked = []
    found = _above_its_start(
        lambda u: asked.append(float(u[0])),
        objective,
        (np.array([2.0]), 1.0),
        verdict,
    )
    # (by halves from -7 to 2: -2.5, -0.25, 0.875, then 1.4375 is no better)
    assert found.res.x[0] == 0.875 and found.res.fun == objective([0.875])
    # The nodes are left set for it
    assert asked[-1] == 0.875
    assert found.maximum == (state if state[0] == "n" else "unverified")
    assert verdict.res.fun == 64.0


def test_a_joint_fit_that_ran_off_has_nan_for_its_standard_errors():
    # As every number that such a fit has no estimate of
    with collecting_warnings():
        model = sp.ParametricCompetingRisks.fit(
            x=[[0.0, 1.0], [3.7015229864411605] * 2, [0.3755792179154143] * 2],
            e=["a", NONE, NONE],
            c=[2, 1, 1],
            tl=[0.0, 0.0, 0.18778960895770716],
        )
        assert model.maximum == "unverified"
        assert np.isnan(model.covariance()).all()
        assert model.covariance().shape == (2, 2)
        assert np.isnan(model.standard_errors()).all()
        assert np.isnan(model.cb([0.4], "a")).all()


def test_what_is_refused_whatever_the_search_ends_at_is_refused_soon(
    monkeypatch,
):
    # Cause c failed once, between 80,000 and 90,000: its law gathers at an
    # age in there, with a shape of 2e11, and was polished for three minutes
    # before the refusal. Counted in steps, not in seconds.
    x = [[80, 90], [2.53] * 2, [50, 60], [6.43] * 2, [0, 10], [2.17] * 2]
    x += [[10, 20], [80, 90], [0.0712] * 2, [0, 10], [22.2] * 2, [0, 10]]
    x += [[70.8] * 2, [20, 30]]
    seen = []
    likelihood = joint.neg_ll

    def counted(*args):
        seen.append(1)
        return likelihood(*args)

    monkeypatch.setattr(joint, "neg_ll", counted)
    with collecting_warnings():
        with pytest.raises(
            NoFiniteMaximumError, match="is not known"
        ) as error:
            sp.ParametricCompetingRisks.fit(
                x=1000.0 * np.array(x, dtype=float),
                e=["c", "a", "b", NONE, "a", "a", "a", "b", "a", "a"]
                + [NONE, "a", "b", "b"],
                c=[2, 0, 2, 1, 2, 0, 2, 2, 0, 2, 1, 2, 0, 2],
                tl=1000.0
                * np.array(
                    [0, 1.26, 25, 3.21, 0, 1.08] + [0] * 4 + [11.1, 0, 0, 0]
                ),
                dist=sp.Gamma,
            )
    assert "for cause 'c', one age fits every failure" in str(error.value)
    assert len(seen) < 400


@pytest.mark.parametrize("digits", [13, 16])
def test_the_last_digits_do_not_decide_between_a_fit_and_a_refusal(
    digits, monkeypatch
):
    # The data of test_alone.test_a_law_that_shrinks_inside_a_window_is_no_
    # peak: a law of b with a shape of 800 held the search up at 23.8, or
    # not, by the processor. Played here by noise in the last digits of the
    # likelihood and its slopes: 5 of 42 such draws were refused, these two
    # among them.
    rng = np.random.default_rng(digits)
    real = joint.value_and_grad

    def noisy(function):
        exact = real(function)

        def value_and_slopes(u):
            value, slopes = exact(u)
            value = value * (1 + 1e-15 * rng.normal())
            slopes = slopes * (1 + 1e-15 * rng.normal(size=slopes.shape))
            return value, slopes + 1e-16 * rng.normal(size=slopes.shape)

        return value_and_slopes

    monkeypatch.setattr(joint, "value_and_grad", noisy)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.ParametricCompetingRisks.fit(
            [[0, 1], [0, 1], [1, 2], [1, 2], [1, 2]],
            ["a", NONE, "a", "b", NONE],
            c=[2] * 5,
            n=[4, 1, 5, 6, 1],
        )
    assert model.maximum == "no finite maximum"
    shares = np.array([5 / 17, 12 / 17, 5 / 11, 6 / 11])
    most = np.sum([5, 12, 5, 6] * np.log(shares))
    assert model.neg_ll() == pytest.approx(-most, abs=1e-5)


def test_a_search_is_not_left_where_another_cause_can_be_told_of():
    # Cause a's law gathers inside its window, at which the second search was
    # left and the data refused: but it goes on to where cause b's law is
    # seen to run off, to a failure at the start or never.
    x = [[0.9068238662067418] * 2, [0.6086160585993281] * 2]
    x += [[1.4395822975544713] * 2, [0.0, 1.0], [1.0, 2.0]]
    with pytest.warns(UserWarning, match="No finite maximum.*cause 'b'"):
        model = sp.ParametricCompetingRisks.fit(
            0.001 * np.array(x),
            [NONE, NONE, NONE, "b", "a"],
            c=[1] * 3 + [2] * 2,
        )
    assert model.maximum == "no finite maximum"
    # On its way to the limit, never there: one in five fails from b at the
    # start, and the other four outlive every age but the last.
    limit = -np.log(0.2 * 0.8**4)
    assert limit < model.neg_ll() < limit + 0.01


def test_the_first_search_is_left_too_where_the_fit_is_refused(monkeypatch):
    # Cause b's law gathered with a shape of 6e10 in the first search, and was
    # polished for six minutes before the refusal. Counted in steps.
    seen = []
    likelihood = joint.neg_ll

    def counted(*args):
        seen.append(1)
        return likelihood(*args)

    monkeypatch.setattr(joint, "neg_ll", counted)
    x = [[3.262947118099886] * 2, [3.0, 4.0], [1.7189498695794259] * 2]
    x += [[12.0, 13.0], [12.0, 13.0], [6.0, 7.0]]
    with collecting_warnings():
        with pytest.raises(
            NoFiniteMaximumError, match="is not known"
        ) as error:
            sp.ParametricCompetingRisks.fit(
                x=x, e=list("aacbaa"), c=[0, 2, 0, 2, 2, 2], dist=sp.Gamma
            )
    assert "for cause 'b', one age fits every failure" in str(error.value)
    assert len(seen) < 600


@pytest.mark.parametrize("second, ends_at", [(7.5, 7.4), (7.3, 7.3)])
def test_a_peak_has_to_beat_where_the_first_search_would_have_ended(
    second, ends_at, monkeypatch
):
    # The first search is left at 7.6, and would have ended at 7.4: a peak at
    # 7.5, found by the second, is not the higher of the two.
    first, other = np.array([1.0]), np.array([2.0])

    def fitted(theta, value, maximum):
        return joint.JointFit(theta, [theta], None, value, maximum, 1, 1.0)

    def search(data, init, below=np.nan, refused=None):
        if init is other:
            return fitted(other, second, "not proven")
        if refused is not None and refused(first):
            return None
        return fitted(first, 7.4, "unverified")

    monkeypatch.setattr(joint, "_search", search)
    monkeypatch.setattr(joint, "neg_ll", lambda theta, data: 7.6)
    data = SimpleNamespace(adapt=lambda theta: None, sizes=[1], n_ic=1.0)
    with collecting_warnings():
        found = joint.fit(
            data, first, lambda: other, refused=lambda theta: theta is first
        )
    assert found.neg_ll == ends_at
