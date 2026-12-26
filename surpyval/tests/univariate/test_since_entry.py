"""Likelihoods with units that entered late at a steep hazard, against their
formulas with 60 digits: the log survival to an entry is a huge number in a
unit's row and in its window, and beside it the other rows were lost (#2367).
"""

import warnings

import numpy as np
import pytest
from autograd import grad, hessian

import surpyval as sp
from surpyval.univariate.parametric import _since_entry

mpmath = pytest.importorskip("mpmath")
mp, mpf = mpmath.mp, mpmath.mpf

#: xl, xr, c, n, tl, tr, covariate: each kind of row after a late entry, in
#: windows that end too, and ordinary ones beside them
ROWS = [
    (34.9, 34.9, -1, 13, 28.7, np.inf, 0),
    (30.0, 33.0, -1, 4, 28.7, np.inf, 1),
    (30.0, 30.0, -1, 7, 20.1, 40.0, 1),
    (3.0, 3.0, 0, 3, -np.inf, np.inf, 0),
    (5.0, 5.0, 1, 2, -np.inf, np.inf, 1),
    (4.0, 4.0, 0, 2, 1.0, np.inf, 1),
    (2.0, 4.5, 2, 5, -np.inf, np.inf, 0),
    (3.5, 3.5, 1, 2, 2.0, 9.0, 1),
]
#: The same with units whose late rows say something
MORE = [
    (28.9, 28.9, 0, 5, 28.7, np.inf, 0),
    (28.8, 28.8, 1, 3, 28.7, np.inf, 1),
    (28.8, 28.9, 2, 2, 28.7, np.inf, 0),
    (28.8, 28.8, 1, 2, 28.7, 29.5, 1),
]


def data_of(rows):
    xl, xr, c, n, tl, tr, Z = (np.array(v) for v in zip(*rows))
    x = np.column_stack([np.where(c == 2, xl, xr), xr])
    data = sp.SurpyvalData(x, c, n, t=np.column_stack([tl, tr]))
    data.add_covariates(Z[:, None].astype(float))
    return data


def gumbel(x, mu, sigma):
    z = (x - mu) / sigma
    return mpmath.exp(z), z - mpmath.log(sigma)


def gompertz(x, shape, rate):
    if x <= 0:
        return mpf(0), mpmath.log(rate)
    hazard = rate / shape * mpmath.expm1(shape * x)
    return hazard, mpmath.log(rate) + shape * x


def weibull(x, alpha, beta):
    if x <= 0:
        return mpf(0), -mpmath.inf
    z = mpmath.log(x / alpha)
    return mpmath.exp(beta * z), mpmath.log(beta / alpha) + (beta - 1) * z


LIVES = {
    "Gumbel": (gumbel, [(5.0, 0.6), (4.0, 1.0), (6.0, 3.0)]),
    "Weibull": (weibull, [(3.0, 17.0), (4.0, 11.0), (6.0, 1.5)]),
    "Gompertz": (gompertz, [(1.58, 1e-3), (0.7, 1e-2), (0.1, 0.1)]),
}


def with_covariate(kind, life, own, b, z):
    """The cumulative hazard and the log hazard at an age, of a unit with
    the covariate ``z``."""
    by = mpmath.exp(b * z)

    def at(x):
        if kind == "AFT":
            H, log_h = life(x * by, *own)
            return H, log_h + b * z
        H, log_h = life(x, *own)
        if kind == "PH":
            return H * by, log_h + b * z
        if kind == "PO":
            # (the odds of survival times ``by``)
            S = mpmath.exp(-H)
            all_of = 1 - S + by * S
            return mpmath.log(all_of) + H - b * z, log_h - mpmath.log(all_of)
        return H, log_h

    return at


def exactly(rows, life, own, kind="", b=0.0, gamma=0.0, hr=1.0):
    with mp.workdps(60):
        own, total = [mpf(v) for v in own], mpf(0)
        for xl, xr, c, n, tl, tr, z in rows:
            at = with_covariate(kind, life, own, mpf(b), z)

            def H(age):
                if np.isinf(age):
                    return mpf(0) if age < 0 else mpmath.inf
                return hr * at(mpf(age) - mpf(gamma))[0]

            def failed(since, until):
                return mpmath.log(-mpmath.expm1(H(since) - H(until)))

            low = {-1: tl, 0: xr, 1: xr, 2: xl}[c]
            term = H(tl) - H(low)
            if c == 0:
                term += mpmath.log(hr) + at(mpf(xr) - mpf(gamma))[1]
            elif c != 1 or np.isfinite(tr):
                term += failed(low, tr if c == 1 else xr)
            if np.isfinite(tr):
                term -= failed(tl, tr)
            total += n * term
        return float(total)


CASES = [(name, own) for name, (_, params) in LIVES.items() for own in params]


@pytest.mark.parametrize("rows", [ROWS, ROWS + MORE], ids=["sure", "all"])
@pytest.mark.parametrize("name, own", CASES)
def test_one_sample(name, own, rows):
    data, dist, life = data_of(rows), getattr(sp, name), LIVES[name][0]
    for gamma, hr in ((0.0, 1.0), (0.0, 1.7), (-0.5, 1.0)):
        ours = -dist._neg_ll_func(data, *own, gamma, 0.0, 1.0, hr=hr)
        exact = exactly(rows, life, own, gamma=gamma, hr=hr)
        assert ours == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("rows", [ROWS, ROWS + MORE], ids=["sure", "all"])
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
@pytest.mark.parametrize("name, own", CASES)
def test_regressions(name, own, kind, rows):
    data, life = data_of(rows), LIVES[name][0]
    fitter = getattr(sp, kind)(getattr(sp, name))
    b = 0.04 if kind == "AFT" else 0.4
    ours = -fitter.neg_ll(data, *own, b)
    exact = exactly(rows, life, own, kind, b)
    assert ours == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("name, own", CASES)
def test_slopes(name, own):
    """A search goes by them."""
    data, dist, life = data_of(ROWS), getattr(sp, name), LIVES[name][0]
    own = np.array(own)
    slope = grad(lambda v: -dist._neg_ll_func(data, *v, 0.0, 0.0, 1.0))(own)
    for i in range(2):
        step = np.zeros(2)
        step[i] = 1e-6 * own[i]
        up, down = own + step, own - step
        rise = exactly(ROWS, life, up) - exactly(ROWS, life, down)
        rise /= up[i] - down[i]
        assert slope[i] == pytest.approx(rise, rel=1e-5, abs=1e-5)


def test_ordinary_data_are_added_up_as_they_were(monkeypatch):
    """To the last bit: nothing is read from its entry on."""

    def never(*args):
        raise AssertionError("read from an entry on")

    data = data_of([(*r[:4], min(r[4], 2.0), *r[5:]) for r in ROWS[3:]])
    monkeypatch.setattr(_since_entry, "STEEP", np.nan)
    before = sp.Gumbel._neg_ll_func(data, 6.0, 3.0, 0.0, 0.0, 1.0)
    monkeypatch.undo()
    for module in ("parametric.parametric_fitter", "regression._likelihood"):
        monkeypatch.setattr(f"surpyval.univariate.{module}.is_steep", never)
    assert before == sp.Gumbel._neg_ll_func(data, 6.0, 3.0, 0.0, 0.0, 1.0)
    sp.PH(sp.Gumbel).neg_ll(data, 6.0, 3.0, 0.4)


@pytest.mark.parametrize("entry", [18.0, 24.0, 40.0])
def test_a_late_unit_does_not_ruin_a_fit(entry):
    """It is as good as sure to have failed: the fit is that of the others,
    and it was one at which a rounded 0 passed for the likelihood."""
    x, c = [4.0, 5.0, 5.5, 6.0, entry + 0.2], [0, 0, 0, 1, -1]
    before = [-np.inf] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gumbel.fit(x, c=c, tl=[*before, entry])
    assert model.params == pytest.approx([5.63609, 0.79238], abs=1e-3)
    assert model.neg_ll() == pytest.approx(5.341178, abs=1e-5)


@pytest.mark.parametrize("kind", ["", "PH", "AFT", "PO"])
@pytest.mark.parametrize(
    "name, own",
    [
        ("Gumbel", (5.0, 2.04)),
        ("Weibull", (4.0, 4.9)),
        ("Gompertz", (0.52, 1e-3)),
    ],
)
def test_both_forms_agree_where_one_takes_over(name, own, kind, monkeypatch):
    """The sum of the windows is some 1e5 here. Its value, slope and second
    derivatives are of the one form, whichever, and are those of the other."""
    data, dist = data_of(ROWS + MORE), getattr(sp, name)
    if kind:
        fitter, own = getattr(sp, kind)(dist), (*own, 0.03)
        fun = lambda v: -fitter.neg_ll(data, *v)  # noqa: E731
    else:
        fun = lambda v: -dist._neg_ll_func(data, *v, 0, 0, 1)  # noqa: E731
    forms = []
    # (never read from the entry on, always, and as it is)
    for huge, steep in ((np.inf, -1e4), (0.0, -1e4), (1e5, -1e4)):
        monkeypatch.setattr(_since_entry, "HUGE", huge)
        monkeypatch.setattr(_since_entry, "STEEP", steep)
        at = np.array(own)
        forms.append([f(at) for f in (fun, grad(fun), hessian(fun))])
    for before, after, used in zip(*forms):
        size = max(1.0, np.max(np.abs(before)))
        assert after == pytest.approx(before, abs=1e-8 * size)
        assert np.all(used == before) or np.all(used == after)


@pytest.mark.parametrize("name", ["Gumbel", "Gompertz"])
def test_a_late_unit_does_not_ruin_the_likelihood_ratio_bounds(name):
    """They have the likelihood's terms added up by themselves. At an entry
    of 60 a Gumbel's bounds on the survival were 0 and 1."""
    dist = getattr(sp, name)
    x, c = [4.0, 5.0, 5.5, 6.0], [0, 0, 0, 1]
    late = dist.fit([*x, 60.5], c=[*c, -1], tl=[*[-np.inf] * 4, 60.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ours = late.cb([5.0], on="sf", method="likelihood-ratio")
    alone = dist.fit(x, c=c).cb([5.0], on="sf", method="likelihood-ratio")
    assert ours == pytest.approx(alone, abs=1e-4)
