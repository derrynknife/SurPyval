"""The least squares fits of the growth models find the closest curve.

The squared distance from a curve to the mean cumulative function (MCF) can
have several dips in the curve's shape: a curve that passes through one
early event and is level after it is a dip of its own. The search stopped
in the dip it started in. Here the fits are compared with the closest of a
fine grid of every shape, written out apart from the package, the scale of
each at its best (the MCF's regression on the curve).
"""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import (
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    Duane,
    EffortClock,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric import nhpp_fitter
from surpyval.recurrent.parametric._best_shape import (
    closest_shape,
    likeliest_shape,
)
from surpyval.utils.recurrent_utils import handle_xicn

MODELS = [
    CrowAMSAA,
    Duane,
    CoxLewis,
    GoelOkumoto,
    MusaOkumoto,
    YamadaDelayedS,
    RayleighDefects,
]


def curves(fitter, t):
    """The curves at the times ``t``, in units of the last, at a fine grid
    of shapes (rows), each up to its scale."""
    bend = 10.0 ** np.arange(-5, 9, 0.01)[:, None]
    if fitter in (CrowAMSAA, Duane):
        return t ** (10.0 ** np.arange(-4, 2.5, 0.01)[:, None])
    if fitter is CoxLewis:
        rise = 10.0 ** np.arange(-5, 2.5, 0.01)[:, None]
        rising = np.exp(rise * (t - 1)) - np.exp(-rise)
        return np.concatenate([-np.expm1(-bend * t), rising])
    if fitter is GoelOkumoto:
        return -np.expm1(-bend * t)
    if fitter is MusaOkumoto:
        return np.log1p(bend * t)
    if fitter is RayleighDefects:
        return -np.expm1(-0.5 * (bend * t) ** 2)
    u = bend * t
    return np.where(
        u < 1e-3, u**2 / 2 - u**3 / 3, -np.expm1(-u) - u * np.exp(-u)
    )


def closest(fitter, q, mcf):
    """The least squared distance over the grid."""
    with np.errstate(all="ignore"):
        f = curves(fitter, q / q.max())
        scale = f @ mcf / np.sum(f * f, axis=1)
        error = np.sum((scale[:, None] * f - mcf) ** 2, axis=1)
    return error[np.isfinite(error)].min()


def awkward(rng):
    """One to three systems, of few events, spread evenly over the time
    watched or over the three decades before its end."""
    x, i, c = [], [], []
    for item in range(rng.integers(1, 4)):
        end, n = round(rng.uniform(2, 10), 2), rng.integers(0, 5)
        share = rng.uniform(size=n)
        t = end * (10 ** (-3 * share) if rng.uniform() < 0.5 else share)
        t = np.unique(np.round(t, 4))
        t = t[(t > 0) & (t < end)]
        x += [*t, end]
        i += [item] * (t.size + 1)
        c += [0] * t.size + [1]
    return {"x": x, "i": i, "c": c}


def mcf_of(data):
    q, r, d = handle_xicn(**data, as_recurrent_data=True).to_xrd()
    return np.asarray(q, dtype=float), np.cumsum(d / r)


def error_of(model, q, mcf):
    return float(np.sum((model.cif(q) - mcf) ** 2))


def test_a_very_early_event():
    # The delayed S-shaped curve through (0.01, 1) and level after it is
    # closer than the smooth one that the search stopped at: a 3.118, b
    # 1.448, at a squared error of 1.090
    x, c = [0.01, 1.65, 2.57, 5.57], [0, 0, 0, 1]
    model = YamadaDelayedS.fit(x, c=c, how="MSE")
    q, mcf = mcf_of({"x": x, "c": c})
    np.testing.assert_array_equal(mcf, [1, 2, 3, 3])
    # through 1, and at the mean of the other three
    assert model.cif(q) == pytest.approx([1, 8 / 3, 8 / 3, 8 / 3], rel=1e-4)
    assert error_of(model, q, mcf) == pytest.approx(2 / 3, rel=1e-6)
    assert model.params == pytest.approx([2.667, 130.5], rel=1e-3)


@pytest.mark.parametrize("fitter", MODELS, ids=lambda f: f.name)
def test_the_fit_is_the_closest_curve(fitter):
    # (the seeds were fixed before the fits were seen)
    rng = np.random.default_rng([2043, 7])
    fitted = 0
    for _ in range(80):
        data = awkward(rng)
        if 0 not in data["c"]:
            continue
        try:
            model = fitter.fit(**data, how="MSE")
        except ValueError:
            continue  # (``test_no_best_fit.py`` has the refusals)
        fitted += 1
        q, mcf = mcf_of(data)
        least = closest(fitter, q, mcf)
        assert error_of(model, q, mcf) < least * (1 + 1e-6) + 1e-9, data
    assert fitted > 40


def test_inflection_s_is_never_further_than_the_goel_okumoto_in_it():
    # psi = 0 is a Goel-Okumoto curve
    rng = np.random.default_rng([2043, 8])
    fitted = 0
    for _ in range(40):
        data = awkward(rng)
        q, mcf = mcf_of(data)
        with warnings.catch_warnings():
            # (an S that steepens to a step has no closest curve)
            warnings.simplefilter("ignore")
            try:
                model = InflectionS.fit(**data, how="MSE")
            except ValueError:
                continue
        fitted += 1
        least = closest(GoelOkumoto, q, mcf)
        assert error_of(model, q, mcf) < least * (1 + 1e-6) + 1e-9, data
    assert fitted > 20


@pytest.mark.parametrize("fitter", MODELS, ids=lambda f: f.name)
def test_a_fit_that_was_the_closest_does_not_move(fitter, monkeypatch):
    # Ordinary data: the search from the default start already found the
    # closest curve, and the answer is the same to the last bit
    rng = np.random.default_rng([2043, 9])
    samples = []
    for _ in range(12):
        n, end = rng.integers(8, 30), rng.uniform(50, 500)
        t = np.sort(end * rng.uniform(size=n) ** rng.uniform(1.2, 2.0))
        samples.append(([*t, end], [0] * n + [1]))

    def answers():
        for x, c in samples:
            try:
                yield fitter.fit(x, c=c, how="MSE").params.tolist()
            except ValueError as error:
                yield str(error)

    now = list(answers())
    assert sum(isinstance(answer, list) for answer in now) > 8
    monkeypatch.setattr(nhpp_fitter, "closest_shape", lambda *_: None)
    assert list(answers()) == now


def test_on_the_effort_clock():
    # The same event times on a clock at twice the speed: the same curve
    x, c = [0.01, 1.65, 2.57, 5.57], [0, 0, 0, 1]
    clock = EffortClock(YamadaDelayedS, ([10.0], [20.0]))
    model = clock.fit(x, c=c, how="MSE")
    plain = YamadaDelayedS.fit(x, c=c, how="MSE")
    assert model.cif(x) == pytest.approx(plain.cif(x), rel=1e-4)


def test_models_with_no_grid_are_searched_as_they_were():
    q, mcf = np.array([1.0, 2.0, 8.0]), np.array([1.0, 2.0, 3.0])
    # (a change point has a parameter of its own)
    assert closest_shape(ChangePoint(GoelOkumoto, tau=5.0), q, mcf) is None
    x, c = [1, 2, 8, 10], [0, 0, 0, 1]
    data = handle_xicn(x, c=c, as_recurrent_data=True)
    assert likeliest_shape(InflectionS, data) is None
    cut = handle_xicn([1, 2, 8], tr=10, as_recurrent_data=True)
    assert likeliest_shape(GoelOkumoto, cut) is None
    model = ChangePoint(GoelOkumoto, tau=5.0).fit(x, c=c, how="MSE")
    assert model.maximum == "not applicable"
