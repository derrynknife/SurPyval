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
        monkeypatch.setattr(f"surpyval.univariate.{module}.ways_of", never)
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


def test_a_weighted_gompertz_with_late_entries_has_bounds():
    """Its own likelihood of the rows that entered late took their counts from
    the data and not from the split rows: with them a Wald bound was the
    estimate itself. Weights that are all alike are no weights, but for the
    covariance, which is then near the plain one."""
    rng = np.random.default_rng(2361)
    entry = rng.uniform(0, 4, 200) * (rng.random(200) < 0.5)
    x = entry + rng.exponential(3, 200)
    plain = sp.Gompertz.fit(x, tl=entry)
    model = sp.Gompertz.fit(x, tl=entry, w=np.full(200, 2.0))
    assert model.params == pytest.approx(plain.params, rel=1e-6)
    for name in ("shape", "rate"):
        wide = np.diff(model.param_cb(name)) / np.diff(plain.param_cb(name))
        assert wide == pytest.approx(1.0, abs=0.25)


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


def mirrored(rows):
    """The rows with time run backwards: a late entry is a window that ends
    long before the others failed."""
    flip = {0: 0, 1: -1, -1: 1, 2: 2}
    return [
        (-xr, -xl, flip[c], n, -tr, -tl, z) for xl, xr, c, n, tl, tr, z in rows
    ]


@pytest.mark.parametrize("kind", ["", "PH", "PO"])
@pytest.mark.parametrize("rows", [ROWS, ROWS + MORE], ids=["sure", "all"])
@pytest.mark.parametrize("own", LIVES["Gumbel"][1])
def test_a_window_that_ends_long_before(own, rows, kind):
    """The GumbelLEV is the Gumbel with time run backwards, and its value and
    slopes are that one's (#2388)."""
    if kind:
        # (whose covariates act on the survival: at none of them)
        rows = [(*row[:6], 0) for row in rows]
    data = data_of(mirrored(rows))
    if kind:
        fitter = getattr(sp, kind)(sp.GumbelLEV)

        def ours(v):
            return -fitter.neg_ll(data, -v[0], v[1], 0.0)

    else:

        def ours(v):
            return -sp.GumbelLEV._neg_ll_func(data, -v[0], v[1], 0, 0, 1)

    at = np.array(own)
    assert ours(at) == pytest.approx(exactly(rows, gumbel, own), rel=1e-9)
    slope = grad(ours)(at)
    for i in range(2):
        step = np.zeros(2)
        step[i] = 1e-6 * at[i]
        rise = exactly(rows, gumbel, at + step)
        rise -= exactly(rows, gumbel, at - step)
        rise /= 2e-6 * at[i]
        assert slope[i] == pytest.approx(rise, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("share", [0.7, 1.0])
def test_a_window_that_ends_long_before_with_a_share(share):
    """A unit seen to fail by the end of its window is of the share that
    can: it says nothing of how large that is."""
    early = mirrored(ROWS[:1] + MORE[:3])
    data = data_of(early)
    alone = sp.GumbelLEV._neg_ll_func(data, -5.0, 0.6, 0.0, 0.0, 1.0)
    ours = sp.GumbelLEV._neg_ll_func(data, -5.0, 0.6, 0.0, 0.0, share)
    assert ours == pytest.approx(alone, rel=1e-12)


FAILURES = [4.0, 5.0, 5.5, 6.0]


@pytest.mark.parametrize("far", [18.0, 24.0, 60.0])
def test_fits_with_a_share_and_with_a_window_that_ends(far):
    """A log-likelihood of 0 was reported for -9.62, and for -46.68."""
    alone = sp.Gumbel.fit(FAILURES, c=[0, 0, 0, 1])
    x, c = [*FAILURES, far + 0.5], [0, 0, 0, 1, -1]
    late = [*[-np.inf] * 4, far]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        share = sp.Gumbel.fit(x, c=c, tl=late, lfp=True)
        ends = sp.GumbelLEV.fit(
            [-v for v in x], c=[-v for v in c], tr=[-v for v in late]
        )
    assert share.lfp_p == 1
    assert share.params == pytest.approx(alone.params, rel=1e-3)
    mu, sigma = ends.params
    assert (-mu, sigma) == pytest.approx(tuple(alone.params), rel=1e-3)
    for model in (share, ends):
        assert model.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-6)


def test_a_share_with_a_window_far_out_at_both_ends():
    """The units that never fail are outside it: the share cancels, and the
    late unit says next to nothing."""
    x, c = [*FAILURES, 40.5], [0, 0, 0, 1, -1]
    window = dict(tl=[*[-np.inf] * 4, 40.0], tr=[*[np.inf] * 4, 42.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alone = sp.Gumbel.fit(FAILURES, c=c[:4], lfp=True)
        model = sp.Gumbel.fit(x, c=c, lfp=True, **window)
    assert model.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-8)
    assert model.lfp_p == pytest.approx(alone.lfp_p, abs=1e-4)
    data = model.surv_data
    others = sp.SurpyvalData(FAILURES, c[:4])
    for own, rest in (((5.0, 0.4), 0.0), ((5.0, 12.0), None)):
        ours = -sp.Gumbel._neg_ll_func(data, *own, 0.0, 0.0, 0.8)
        ours += sp.Gumbel._neg_ll_func(others, *own, 0.0, 0.0, 0.8)
        if rest is None:
            alive = [mpmath.exp(-gumbel(v, *own)[0]) for v in (40, 40.5, 42)]
            rest = mpmath.log((alive[0] - alive[1]) / (alive[0] - alive[2]))
        assert ours == pytest.approx(float(rest), abs=1e-9)


def mixture_exactly(rows, params, w):
    """The log-likelihood of a mixture of Gumbels, with 300 digits."""
    with mp.workdps(300):
        parts = [
            (mpf(float(v)), mpf(float(m)), mpf(float(s)))
            for v, (m, s) in zip(w, params)
        ]

        def alive(x):
            if np.isinf(x):
                return mpf(1 if x < 0 else 0)
            return sum(
                v * mpmath.exp(-gumbel(x, m, s)[0]) for v, m, s in parts
            )

        total = mpf(0)
        for xl, xr, c, n, tl, tr, _ in rows:
            if c == 0:
                seen = mpf(0)
                for v, m, s in parts:
                    H, log_h = gumbel(mpf(xl), m, s)
                    seen += v * mpmath.exp(log_h - H)
            else:
                since, until = {-1: (tl, xr), 1: (xl, tr), 2: (xl, xr)}[c]
                seen = alive(since) - alive(until)
            seen /= alive(tl) - alive(tr)
            total += n * mpmath.log(seen)
        return float(total)


@pytest.mark.parametrize("entry", [14.0, 17.0, 24.0, 60.0])
def test_a_mixture_with_a_late_unit(entry):
    """No component explained the unit found failed long after the others,
    and it cost 10,000 (#2388)."""
    x = [4, 4.2, 4.4, 5, 5.5, 6, 9, 9.5, 10, 10.4]
    c, before = [0] * 9 + [1], [-np.inf] * 10
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.MixtureModel.fit(
            np.array([*x, entry + 0.5]),
            dist=sp.Gumbel,
            m=2,
            c=[*c, -1],
            tl=[*before, entry],
        )
    assert model.maximum == "local maximum"
    rows = [(v, v, k, 1, -np.inf, np.inf, 0) for v, k in zip(x, c)]
    rows.append((entry + 0.5, entry + 0.5, -1, 1, entry, np.inf, 0))
    exact = mixture_exactly(rows, model.params, model.w)
    assert -model.neg_ll() == pytest.approx(exact, abs=1e-9)
    assert exact == pytest.approx(-18.23039, abs=1e-4)

    def value(v):
        return -model.neg_ll_of(model.w, v.reshape(2, 2))

    # (away from the maximum, where the slopes are not 0)
    at = np.array([5.0, 0.8, 10.0, 0.7])
    slope = grad(value)(at)
    for i in range(4):
        step = 1e-6 * np.eye(4)[i]
        rise = mixture_exactly(rows, (at + step).reshape(2, 2), model.w)
        rise -= mixture_exactly(rows, (at - step).reshape(2, 2), model.w)
        assert slope[i] == pytest.approx(rise / 2e-6, rel=1e-5, abs=1e-6)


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


def test_a_model_without_a_hazard_of_its_own():
    """``hf`` is asked for in an exact failure of a unit far out, and a model
    need not have it."""
    from surpyval.univariate.regression._likelihood import regression_neg_ll

    class Bare:
        support = (-np.inf, np.inf)
        log_df = staticmethod(lambda x, Z, *p: sp.Gumbel.log_df(x, *p))
        log_sf = staticmethod(lambda x, Z, *p: sp.Gumbel.log_sf(x, *p))
        log_ff = staticmethod(lambda x, Z, *p: sp.Gumbel.log_ff(x, *p))
        ff = staticmethod(lambda x, Z, *p: sp.Gumbel.ff(x, *p))

    class WithHazard(Bare):
        hf = staticmethod(lambda x, Z, *p: sp.Gumbel.hf(x, *p))

    data = sp.SurpyvalData([4.0, 5.0, 20.001], [0, 0, 0], tl=[0.0, 0.0, 20.0])
    data.add_covariates(np.zeros((3, 1)))
    own = (5.0, 1.0)
    # (an entry at which the cumulative hazard is 3.3e6)
    ours = regression_neg_ll(Bare(), data, *own)
    assert ours == pytest.approx(
        regression_neg_ll(WithHazard(), data, *own), rel=1e-9
    )


def at_its_end(ages, end, z=0.0):
    """Failures at 1 and 2 and at the ``ages``, whose windows ended at
    ``end``."""
    x = np.array([*ages, 1.0, 2.0])
    tr = np.array([*[end] * len(ages), 9.0, 9.0])
    t = np.column_stack([np.full(len(x), -np.inf), tr])
    n = [3] * len(ages) + [1, 2]
    data = sp.SurpyvalData(x, None, n, t, group_and_sort=False)
    data.add_covariates(np.array([*[z] * len(ages), 1.0, 1.0])[:, None])
    return data


@pytest.mark.parametrize("end", [-30.0, -38.0, -42.0, -300.0])
@pytest.mark.parametrize("kind", ["", "share", "PH", "AFT", "PO"])
def test_a_failure_at_the_very_end_of_its_window(end, kind):
    """Its density given that it had failed by then is the rate at which that
    chance grows, exp(-(x - mu) / sigma) / sigma for a GumbelLEV; taken from
    two huge logs it was anything, and then no number."""
    if kind in ("", "share"):
        share = 0.4 if kind else 1.0

        def value(v, ages):
            data = at_its_end(ages, end)
            return -sp.GumbelLEV._neg_ll_func(data, v[0], v[1], 0, 0, share)

    else:
        fitter = getattr(sp, kind)(sp.GumbelLEV)

        def value(v, ages):
            return -fitter.neg_ll(at_its_end(ages, end), v[0], v[1], 0.3)

    def own(v):
        return value(v, [end]) - value(v, [])

    mu, sigma = v = np.array([0.3, 1.2])
    far = (end - mu) / sigma
    assert own(v) == pytest.approx(-3 * (far + np.log(sigma)), rel=1e-12)
    assert grad(own)(v) == pytest.approx(
        [3 / sigma, 3 * (far - 1) / sigma], rel=1e-9
    )
    second = [
        [0.0, -3 / sigma**2],
        [-3 / sigma**2, 3 * (1 - 2 * far) / sigma**2],
    ]
    assert hessian(own)(v) == pytest.approx(np.array(second), rel=1e-8)
    # One last place before the end, which is far where the chance is steep
    before = np.nextafter(end, -np.inf)
    lost = np.exp(-far) * np.expm1((end - before) / sigma)
    assert value(v, [before]) - value(v, []) == pytest.approx(
        -3 * ((before - mu) / sigma + np.log(sigma) + lost), rel=1e-6
    )


@pytest.mark.parametrize("end", [-20.0, -42.0])
def test_a_mixture_with_a_failure_at_the_very_end_of_its_window(end):
    """The likelier component to have failed by then is all that counts."""
    x, tr = [end, 1.0, 1.4, 2.0, 5.0, 5.5, 6.1], [end, *[20.0] * 6]
    own, w = np.array([[0.3, 1.2], [5.0, 0.5]]), np.array([0.4, 0.6])

    def value(first):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.MixtureModel.fit(
                x[first:], dist=sp.GumbelLEV, m=2, tr=tr[first:]
            )
        return -model.neg_ll_of(w, own)

    far = (end - 0.3) / 1.2
    got = value(0) - value(1)
    assert got == pytest.approx(-far - np.log(1.2), rel=1e-12)
