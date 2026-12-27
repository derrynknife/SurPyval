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
from surpyval.utils.silent_rows import telling
from surpyval.utils.weights import with_counts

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


@pytest.mark.parametrize("kind", ["", "PH", "AFT", "PO"])
@pytest.mark.parametrize("name", ["Gumbel", "Gompertz"])
def test_the_slope_in_the_counts_is_each_row(name, kind):
    """A robust covariance takes the derivative in counts that it puts in the
    data's split rows: the late ones had none, and the bounds of a fit with
    weights were too narrow."""
    rows, own = ROWS + MORE, LIVES[name][1][0]
    data, dist = data_of(rows), getattr(sp, name)
    if kind:
        fitter = getattr(sp, kind)(dist)

        def total(v):
            return -fitter.neg_ll(with_counts(data, v), *own, 0.03)

    else:

        def total(v):
            return -dist._neg_ll_func(with_counts(data, v), *own, 0, 0, 1)

    life, b = LIVES[name][0], 0.03 if kind else 0.0
    each = [
        exactly([(*row[:3], 1, *row[4:])], life, own, kind, b) for row in rows
    ]
    ours = grad(total)(np.ones(len(rows)))
    assert ours == pytest.approx(each, rel=1e-9, abs=1e-12)


def test_the_bounds_of_a_weighted_fit():
    """The sandwich of the rows' own slopes, by differences."""
    rng = np.random.default_rng(2367)
    x = 5 + 0.6 * np.log(rng.exponential(size=25))
    late = np.array([11.5, 12.0, 12.5])
    data = dict(
        x=[*x, *(late + 0.4)],
        c=[0] * 25 + [-1] * 3,
        tl=[*[-np.inf] * 25, *late],
    )
    w = rng.uniform(0.5, 2.0, 28)
    model = sp.Gumbel.fit(**data, w=w)
    params = np.asarray(model.params, dtype=float)

    def of_row(i, v):
        row = [(data["x"][i],) * 2 + (data["c"][i], 1, data["tl"][i])]
        return exactly([(*row[0], np.inf, 0)], gumbel, v)

    steps = 1e-5 * np.eye(2)
    scores = np.array(
        [
            [
                (of_row(i, params + s) - of_row(i, params - s)) / 2e-5
                for s in steps
            ]
            for i in range(28)
        ]
    )

    def slope(v):
        return grad(
            lambda u: -sp.Gumbel._neg_ll_func(model.surv_data, *u, 0, 0, 1)
        )(v)

    bend = [(slope(params + s) - slope(params - s)) / 2e-5 for s in steps]
    scale = w * 28 / w.sum()
    # (the late rows are as good as sure: a slope that is there, and tiny)
    inverse = np.linalg.inv(-np.array(bend))
    middle = (scores * scale[:, None] ** 2).T @ scores
    sandwich = inverse @ middle @ inverse
    ours = np.asarray(model.covariance())
    ratio = np.diag(ours) / np.diag(sandwich)
    # (but for a correction of the size of the sample)
    assert ratio == pytest.approx([ratio[0]] * 2, rel=1e-4)
    assert 1 - 1e-4 < ratio[0] < 28 / 25


@pytest.mark.parametrize("kind", ["PH", "AFT"])
def test_the_checks_of_a_regression(kind):
    """``diagnose`` asks for the likelihood of rows it has split itself, and
    of models that are none of the package's."""
    rng = np.random.default_rng(4)
    z = rng.integers(0, 3, 60).astype(float)
    x = np.append(5 * rng.weibull(6, 60), 40.3)
    model = getattr(sp, f"Weibull{kind}").fit(
        x,
        Z=np.append(z, 1.0)[:, None],
        c=[*[0] * 60, -1],
        tl=[*[0.0] * 60, 40.0],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert str(model.diagnose())


def test_a_row_that_says_no_more_than_its_window():
    """One found failed over the whole of it: the search leaves it out of the
    split data, and the counts of the units that entered late failed on it
    ("boolean index did not match")."""
    x = [[3, 3], [2, 3], [5, 6], [4, 4], [7, 7]]
    c, n = [0, 2, 2, 0, 1], [3, 2, 1, 2, 2]
    tl, tr = [1, 2, 4, 0.5, 3], [np.inf, 3, *[np.inf] * 3]
    model = sp.Gompertz.fit(x, c, n, tl=tl, tr=tr)
    rest = [0, 2, 3, 4]
    x, c, n, tl = (np.asarray(v)[rest] for v in (x, c, n, tl))
    alone = sp.Gompertz.fit(x, c, n, tl=tl)
    assert model.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-7)
    assert model.params == pytest.approx(alone.params, rel=1e-3)
    data = telling(model.surv_data, sp.Gompertz)
    # (the data are in the order of their ages, the row of 2 to 3 first)
    assert data.x[0].tolist() == [2, 3]
    counts = _since_entry.split_counts(data)
    assert counts.tolist() == [0, *data.n[1:]]


@pytest.mark.parametrize("kind", ["PH", "AFT"])
@pytest.mark.parametrize("own", [(-1.0, 2e5), (-2.0, 3e5)])
def test_a_hazard_that_falls_much_after_the_entry(own, kind):
    """A unit that entered at 20 and was found failed at 40: its chance was
    taken from the hazard at 30, and its log was 7 and 16 too low."""
    fitter = getattr(sp, kind)(sp.Gompertz)
    rows = [(5, 0, -np.inf), (6, 0, -np.inf), (7, 1, -np.inf), (40, -1, 20)]

    def log_likelihood(rows):
        x, c, tl = (np.array(v, dtype=float) for v in zip(*rows))
        data = sp.SurpyvalData(x, c.astype(int), tl=tl)
        data.add_covariates(np.zeros((len(x), 1)))
        return -fitter.neg_ll(data, *own, 0.0)

    shape, rate = own
    # (what it gathers from 20 to 40, with no difference of large numbers)
    gathered = rate / -shape * np.exp(20 * shape) * -np.expm1(20 * shape)
    right = np.log(-np.expm1(-gathered))
    ours = log_likelihood(rows) - log_likelihood(rows[:3])
    assert ours == pytest.approx(right, abs=1e-8)
