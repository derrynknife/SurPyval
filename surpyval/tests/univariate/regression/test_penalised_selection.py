"""Sure independence screening (``sure_screening``), stability selection
(``stability_selection``) and the adaptive lasso (``penalty_path(...,
adaptive=...)``).

R could not be run where these were written, so the references are exact
or independent:

- screening by correlation (R ``SIS`` 1.5's ranking for a Cox model,
  ``abs(cor(x, y[, 1]))``) against the squared correlations in exact
  arithmetic, and by likelihood against a Breslow partial likelihood
  maximised by Newton's method written out here;
- the bounds on the expected number of false selections, and the third of
  ``q``, ``cutoff`` and ``pfer`` from the other two, against Meinshausen
  and Bühlmann's and Shah and Samworth's formulas (R ``stabs``'
  ``stabsel_parameters``) in exact arithmetic;
- each subsample's selection against the first ``q`` covariates to enter
  that subsample's ``penalty_path``;
- the adaptive lasso against the plain lasso on columns multiplied by the
  initial coefficients (Zou 2006's algorithm), and against itself with
  and without standardisation (the weights make it free of the
  covariates' units).
"""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import (
    CoxPH,
    WeibullAFT,
    penalty_path,
    stability_selection,
    sure_screening,
)
from surpyval.datasets import load_rossi_static
from surpyval.univariate.regression._r_concave import largest_tail
from surpyval.univariate.regression.screening import _iterated, default_d
from surpyval.univariate.regression.stability_selection import (
    pfer_bound,
    stabsel_parameters,
)

COLS = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]


def _rossi():
    df = load_rossi_static()
    return df["week"].to_numpy(float), df[COLS], 1 - df["arrest"].to_numpy()


# -- sure independence screening ---------------------------------------------


def _exact_r2(z, x):
    """The squared correlation of integer columns, exactly."""
    z = [Fraction(int(v)) for v in z]
    x = [Fraction(int(v)) for v in x]
    n = len(z)
    mz, mx = sum(z) / n, sum(x) / n
    szx = sum((a - mz) * (b - mx) for a, b in zip(z, x))
    szz = sum((a - mz) ** 2 for a in z)
    sxx = sum((b - mx) ** 2 for b in x)
    return szx * szx / (szz * sxx)


def test_correlation_ranks_as_r_sis():
    rng = np.random.default_rng(11)
    N, p = 30, 12
    x = rng.integers(1, 60, size=N)
    Z = rng.integers(-5, 6, size=(N, p))
    Z[:, 4] = x // 3 + rng.integers(-2, 3, size=N)  # a strong one
    s = sure_screening(CoxPH.fit, x, Z, d=4, utility="correlation")
    exact = [_exact_r2(Z[:, j], x) for j in range(p)]
    np.testing.assert_allclose(
        s.utility**2, [float(v) for v in exact], rtol=1e-13
    )
    # R's sort(decreasing = TRUE): largest first.
    order = sorted(range(p), key=lambda j: -exact[j])
    assert s.order.tolist() == order
    assert s.kept_index.tolist() == order[:4] and s.kept_index[0] == 4
    assert s.method == "correlation"


def _breslow_max(x, z, event):
    """The maximised Breslow partial log-likelihood of one covariate
    (untied times), by Newton's method from 0."""
    order = np.argsort(x)
    x, z, event = x[order], z[order], event[order]
    b = 0.0
    for _ in range(100):
        w = np.exp(b * z)
        # The risk set of row k is rows k.. (ascending, no ties).
        s0 = np.cumsum(w[::-1])[::-1]
        s1 = np.cumsum((w * z)[::-1])[::-1]
        s2 = np.cumsum((w * z * z)[::-1])[::-1]
        score = np.sum(event * (z - s1 / s0))
        info = np.sum(event * (s2 / s0 - (s1 / s0) ** 2))
        step = score / info
        b += step
        if abs(step) < 1e-14:
            break
    w = np.exp(b * z)
    s0 = np.cumsum(w[::-1])[::-1]
    return float(np.sum(event * (b * z - np.log(s0))))


def test_likelihood_utility_is_the_marginal_partial_likelihood():
    rng = np.random.default_rng(5)
    N, p = 60, 8
    Z = rng.normal(size=(N, p))
    x = rng.exponential(np.exp(-0.8 * Z[:, 2] + 0.5 * Z[:, 5]))
    c = (rng.uniform(size=N) < 0.25).astype(int)
    s = sure_screening(CoxPH.fit, x, Z, c=c, d=3, tie_method="breslow")
    ref = [_breslow_max(x, Z[:, j], 1 - c) for j in range(p)]
    np.testing.assert_allclose(s.utility, ref, rtol=1e-9)
    assert s.kept_index.tolist() == list(np.argsort(ref)[::-1][:3])


def test_default_d_is_sis_for_cox_and_names_follow_the_columns():
    assert default_d(100, 200) == math.floor(100 / (4 * math.log(100))) == 5
    assert default_d(432, 7) == 7
    x, Z, c = _rossi()
    s = sure_screening(CoxPH.fit, x, Z, c=c)
    assert s.d == 7 and sorted(s.kept) == sorted(COLS)
    table = s.table()
    assert list(table.columns) == ["name", "utility", "rank", "kept"]
    assert table["name"].tolist() == s.kept
    assert "kept 7 of 7" in repr(s)
    # Any likelihood fit that takes x and Z: the AFT's marginal fits.
    aft = sure_screening(WeibullAFT.fit, x, Z, c=c, d=2)
    single = [-WeibullAFT.fit(x, Z[[j]], c=c).neg_ll() for j in COLS]
    np.testing.assert_allclose(aft.utility, single, rtol=1e-12)


def test_screening_finds_the_signal_among_many_covariates():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(100, 200))
    x = rng.exponential(np.exp(-(Z[:, 3] - Z[:, 7])))
    s = sure_screening(CoxPH.fit, x, Z)
    assert s.d == 5 and {3, 7} <= set(s.kept_index.tolist())


def test_screening_refusals_and_warnings():
    x, Z, c = _rossi()
    with pytest.raises(ValueError, match="utility"):
        sure_screening(CoxPH.fit, x, Z, c=c, utility="score")
    with pytest.raises(ValueError, match="`d`"):
        sure_screening(CoxPH.fit, x, Z, c=c, d=8)
    with pytest.raises(ValueError, match="one row per unit"):
        sure_screening(CoxPH.fit, x[:-1], Z, c=c)
    flat = Z.assign(one=1.0)
    with pytest.raises(ValueError, match="'one'"):
        sure_screening(CoxPH.fit, x, flat, c=c)
    # A column that separates the events: its marginal fit warns, and the
    # screening says so once, with the count.
    sep = Z.assign(sep=(x < np.median(x)).astype(float))
    xx = x.copy()
    cc = np.where(sep["sep"] == 1, 0, 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = sure_screening(CoxPH.fit, xx, sep, c=cc, d=2)
    ours = [w for w in caught if "marginal fits warned" in str(w.message)]
    assert len(ours) == 1 and "1 of 8" in str(ours[0].message)
    assert s.kept[0] == "sep"


def _masked(seed, p=12, N=120):
    """Covariates 3 and 9 matter with opposite signs and are correlated so
    that covariate 3 has no marginal effect to speak of."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(N, p))
    Z[:, 9] = 0.8 * Z[:, 3] + 0.6 * Z[:, 9]
    x = rng.exponential(np.exp(-(2 * Z[:, 3] - 2.5 * Z[:, 9])))
    return x, Z


def test_iterated_screening_follows_its_steps():
    """Each round against the steps done by hand: the marginal ranking, the
    lasso chosen by BIC, the likelihoods given the kept set."""
    x, Z = _masked(1)
    d = 5
    s = sure_screening(CoxPH.fit, x, Z, d=d, iterate=True, adaptive=True)
    one = sure_screening(CoxPH.fit, x, Z, d=d)
    np.testing.assert_array_equal(s.utility, one.utility)
    kept, joined = [], [int(j) for j in one.order[: 2 * d // 3]]
    for row in s.iterations:
        assert row["added"] == [f"coef_{j}" for j in joined]
        cols = sorted(kept + joined)
        path = penalty_path(
            CoxPH.fit, x, Z[:, cols], l1_ratio=1, adaptive=True
        )
        beta = path.best("bic").params
        kept = [j for j, b in zip(cols, beta) if b != 0]
        assert row["kept"] == [f"coef_{j}" for j in kept]
        assert row["penalizer"] == path.best_penalizer("bic")
        rest = [j for j in range(Z.shape[1]) if j not in kept]
        gain = [-CoxPH.fit(x, Z[:, [*kept, j]]).neg_ll() for j in rest]
        best = np.argsort(-np.array(gain), kind="stable")[: d - len(kept)]
        joined = [rest[k] for k in best]
    assert sorted(s.kept_index) == kept and s.d == len(kept) <= d
    assert s.table()["kept"].sum() == s.d
    assert "Iterated" in repr(s) and s.stopped in ("full", "repeated")


def test_iterated_screening_finds_a_masked_covariate():
    # (ten seeds, fixed before the result was seen)
    once = again = 0
    for seed in range(10):
        x, Z = _masked(100 + seed)
        once += {3, 9} <= set(sure_screening(CoxPH.fit, x, Z, d=3).kept_index)
        s = sure_screening(CoxPH.fit, x, Z, d=3, iterate=True)
        again += {3, 9} <= set(s.kept_index)
    assert again == 10 and once < 5


def test_iterated_screening_stops():
    names = list("abcdef")
    u = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

    def gains(base, others):
        return u[others]

    # The penalised fit always leaves column 0 alone: a set seen before
    out = _iterated(u, 4, gains, lambda cols: ([0], 1.0), 10, names)
    assert out[0] == [0] and out[2] == "repeated" and len(out[1]) == 2
    assert out[1][0]["added"] == ["a", "b"]  # floor(2 * 4 / 3)
    assert out[1][1]["added"] == ["b", "c", "d"]
    # It keeps everything: full
    out = _iterated(u, 4, gains, lambda cols: (cols, 1.0), 10, names)
    assert out[0] == [0, 1, 2, 3] and out[2] == "full"
    # It keeps nothing, twice
    out = _iterated(u, 4, gains, lambda cols: ([], 1.0), 10, names)
    assert out[0] == [] and out[2] == "repeated"
    out = _iterated(u, 4, gains, lambda cols: ([0], 1.0), 1, names)
    assert out[2] == "max_iter"


def test_iterated_screening_refusals():
    x, Z = _masked(1)
    for kw, match in (
        ({"utility": "correlation"}, "utility='likelihood'"),
        ({"l1_ratio": 0}, "`l1_ratio`"),
        ({"criterion": "cv"}, "criterion"),
        ({"max_iter": 0}, "`max_iter`"),
    ):
        with pytest.raises(ValueError, match=match):
            sure_screening(CoxPH.fit, x, Z, iterate=True, **kw)


# -- stability selection: the bounds ------------------------------------------


def _bound(q, p, cutoff, assumption, B):
    q, p, c, B = Fraction(q), Fraction(p), Fraction(cutoff), Fraction(B)
    if assumption == "none":
        return q * q / ((2 * c - 1) * p)
    if c <= Fraction(3, 4):
        const = 2 * (2 * c - 1 - 1 / (2 * B))
    else:
        const = (1 + 1 / B) / (4 * (1 - c + 1 / (2 * B)))
    return q * q / (p * const)


@pytest.mark.parametrize(
    "q, p, cutoff, assumption, B",
    [
        (5, 100, "0.75", "none", 50),
        (8, 200, "0.9", "none", 100),
        (5, 100, "0.75", "unimodal", 50),
        (10, 100, "0.7", "unimodal", 50),
        (8, 200, "0.9", "unimodal", 50),
        (3, 7, "1", "unimodal", 5),
    ],
)
def test_bounds_are_the_papers(q, p, cutoff, assumption, B):
    got = pfer_bound(q, p, float(cutoff), assumption, B)
    exact = _bound(q, p, Fraction(cutoff), assumption, B)
    assert got == pytest.approx(float(exact), rel=1e-14)


def test_the_third_parameter_follows_from_two_as_stabs():
    p, B = 200, 50
    # q from cutoff and pfer: the largest q whose bound is within pfer.
    for assumption in ("none", "unimodal"):
        q, c, bound = stabsel_parameters(p, None, 0.9, 1.0, assumption, B)
        assert _bound(q, p, Fraction("0.9"), assumption, B) <= 1
        assert _bound(q + 1, p, Fraction("0.9"), assumption, B) > 1
        assert c == 0.9 and bound == pytest.approx(
            float(_bound(q, p, Fraction("0.9"), assumption, B)), rel=1e-14
        )
    # MB: cutoff = (q^2 / (pfer p) + 1) / 2.
    q, c, bound = stabsel_parameters(p, 10, None, 1.0, "none", B)
    assert Fraction(c) == (Fraction(100, 200) + 1) / 2 and bound == 1.0
    # Unimodal: the smallest multiple of 1/(2B) above 1/2 with a bound
    # below pfer.
    q, c, bound = stabsel_parameters(p, 10, None, 1.0, "unimodal", B)
    grid = [Fraction(1, 2) + Fraction(k, 2 * B) for k in range(2, B + 1)]
    want = next(g for g in grid if _bound(10, p, g, "unimodal", B) < 1)
    assert Fraction(c).limit_denominator(1000) == want
    with pytest.raises(ValueError, match="Give two"):
        stabsel_parameters(p, 5, None, None, "none", B)
    with pytest.raises(ValueError, match="Give two"):
        stabsel_parameters(p, 5, 0.8, 1.0, "none", B)
    with pytest.raises(ValueError, match="`cutoff`"):
        stabsel_parameters(p, 5, 0.4, None, "none", B)
    with pytest.raises(ValueError, match="`q`"):
        stabsel_parameters(p, 0, 0.8, None, "none", B)
    with pytest.raises(ValueError, match="unimodal bound does not hold"):
        stabsel_parameters(10, 3, 0.55, None, "unimodal", 5)
    # Theorem 2's interval of cutoffs is open at its lower end (here 3/4)
    with pytest.raises(ValueError, match="unimodal bound does not hold"):
        stabsel_parameters(4, 2, 0.75, None, "unimodal", 2)
    # and it needs q / p at most 1 / sqrt(3)
    with pytest.raises(ValueError, match="q of at most p / sqrt"):
        stabsel_parameters(10, 9, 0.6, None, "unimodal", 5)
    with pytest.raises(ValueError, match="q of at most p / sqrt"):
        stabsel_parameters(10, 6, None, 2.0, "unimodal", 50)


def _tail_by_search(theta, t, B, r, rng):
    """The largest ``P(X >= t / B)`` over r-concave mass functions with
    mean at most ``theta``, by a search over every convex ``f^r`` (a sum of
    a constant, a slope either way and a hinge at each point, all with
    weights of at least 0), from several starts."""
    from scipy.optimize import minimize

    mean, best = theta * B, 0.0
    for h in range(t, B + 1):
        i = np.arange(h + 1.0)
        parts = [np.ones(h + 1), i, h - i]
        parts += [np.maximum(i - k, 0) for k in range(1, h)]
        parts = np.array(parts)

        def mass(w, parts=parts):
            # (scaled to 1 at its mode, so that no power overflows)
            g = np.exp(w) @ parts
            f = (g / g.min()) ** (1 / r)
            return f / f.sum()

        def miss(w, i=i, mass=mass):
            f = mass(w)
            return -f[t:].sum() + 50 * max(0.0, i @ f - mean)

        for _ in range(4):
            w = rng.normal(-1, 3, len(parts))
            for _ in range(2):
                w = minimize(
                    miss,
                    w,
                    method="Nelder-Mead",
                    options={"maxiter": 6000, "xatol": 1e-9, "fatol": 1e-12},
                ).x
            f = mass(w)
            if i @ f <= mean * (1 + 1e-9):
                best = max(best, float(f[t:].sum()))
    return best


@pytest.mark.parametrize(
    "B, t, theta, r",
    [
        (3, 2, 0.2, -0.5),
        (4, 3, 0.1, -0.5),
        (4, 3, 0.3, -0.25),
        (5, 4, 0.05, -0.5),
        (4, 2, 0.25, -0.5),
        (5, 3, 0.15, -0.5),
        (6, 4, 0.2, -0.25),
    ],
)
def test_the_r_concave_tail_is_the_largest(B, t, theta, r):
    """No r-concave distribution found by a free search has a larger tail
    than ``largest_tail``, and the search gets there (beyond twice the
    mean: nearer it ``largest_tail`` gives no bound but 1)."""
    ours = largest_tail(theta, t, B, r)
    free = _tail_by_search(theta, t, B, r, np.random.default_rng(1))
    assert free <= ours * (1 + 1e-6)
    if t > math.ceil(round(2 * theta * B, 9)):
        assert free == pytest.approx(ours, rel=1e-3)
    else:
        assert ours == 1.0


def test_r_concave_bound_is_between_no_noise_and_unimodal():
    p, B = 200, 50
    for q in (5, 10, 25):
        bounds = [
            pfer_bound(q, p, k / 100, "r-concave", B) for k in range(52, 101)
        ]
        assert np.all(np.diff(bounds) <= 0)  # a higher cutoff, fewer
        for cutoff in (0.6, 0.75, 0.9, 1.0):
            assert (
                0
                < pfer_bound(q, p, cutoff, "r-concave", B)
                < pfer_bound(q, p, cutoff, "unimodal", B)
            )
    # Nothing is bounded where a subsample can take half the covariates
    assert pfer_bound(p, p, 0.9, "r-concave", B) == p


def test_r_concave_tail_near_the_mean_is_not_bounded():
    """A law that rises first can hold more at a tail near the mean than
    the falling ones searched: (0.02, 0.98) on 0 and 1/7 is r-concave with
    mean 0.14. No bound but 1 is given up to twice the mean."""
    assert largest_tail(0.14, 1, 7, -0.5) == 1.0
    assert largest_tail(0.14, 2, 7, -0.5) == 1.0
    assert largest_tail(0.14, 3, 7, -0.5) < 1.0
    # Nor for a q near half of p at a cutoff near 1/2 (it gave 8.79 for 9
    # of 20 at 0.51), where only p bounds the count
    assert pfer_bound(9, 20, 0.51, "r-concave", 50) == 20
    # The bound that assumes nothing is never the smaller
    for q in range(1, 20):
        for cutoff in (0.51, 0.6, 0.75, 0.9):
            plain = min(20, pfer_bound(q, 20, cutoff, "none", 50))
            ours = pfer_bound(q, 20, cutoff, "r-concave", 50)
            assert ours <= plain * (1 + 1e-12)


def test_r_concave_third_parameter():
    p, B = 200, 50
    q, c, bound = stabsel_parameters(p, None, 0.75, 1.0, "r-concave", B)
    assert bound == pfer_bound(q, p, 0.75, "r-concave", B) <= 1
    assert pfer_bound(q + 1, p, 0.75, "r-concave", B) > 1
    q, c, bound = stabsel_parameters(p, 10, None, 0.2, "r-concave", B)
    assert bound == pfer_bound(10, p, c, "r-concave", B) <= 0.2
    assert pfer_bound(10, p, c - 0.01, "r-concave", B) > 0.2
    with pytest.raises(ValueError, match="No cutoff keeps"):
        stabsel_parameters(p, 150, None, 0.5, "r-concave", B)
    with pytest.raises(ValueError, match="No q of at least 1"):
        stabsel_parameters(3, None, 0.51, 1e-3, "r-concave", B)


def test_r_concave_changes_the_bound_and_not_the_selection():
    x, Z = _simulated()
    kw = {"q": 2, "cutoff": 0.8, "n_subsamples": 6, "random_state": 1}
    plain = stability_selection(CoxPH.fit, x, Z, **kw)
    other = stability_selection(CoxPH.fit, x, Z, assumption="r-concave", **kw)
    np.testing.assert_array_equal(plain.frequencies, other.frequencies)
    assert other.pfer == pfer_bound(2, 10, 0.8, "r-concave", 3)
    assert "r-concave" in repr(other)


# -- stability selection: the subsamples and the selections -----------------


def _simulated(seed=3, N=100, p=10):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(N, p))
    x = rng.exponential(np.exp(-(Z[:, 0] - Z[:, 1])))
    return x, Z


def test_pairs_are_complementary_and_seeded():
    x, Z = _simulated()
    kw = dict(q=2, cutoff=0.75, n_subsamples=6, n_penalties=15)
    a = stability_selection(CoxPH.fit, x, Z, random_state=7, **kw)
    b = stability_selection(CoxPH.fit, x, Z, random_state=7, **kw)
    np.testing.assert_array_equal(a.selections, b.selections)
    assert a.n_subsamples == 6 and a.sampling == "pairs"
    assert a.assumption == "unimodal"
    for k in range(0, 6, 2):
        first, second = a.subsamples[k], a.subsamples[k + 1]
        assert len(first) == 50 and len(second) == 50
        assert set(first).isdisjoint(second)
        assert set(first) | set(second) == set(range(100))
    # The global generator, by default (principle 19).
    np.random.seed(2)
    c = stability_selection(CoxPH.fit, x, Z, **kw)
    np.random.seed(2)
    d = stability_selection(CoxPH.fit, x, Z, **kw)
    np.testing.assert_array_equal(c.selections, d.selections)


def test_each_subsample_selects_the_first_q_to_enter_its_path():
    x, Z, c = _rossi()
    q = 3
    s = stability_selection(
        CoxPH.fit,
        x,
        Z,
        c=c,
        q=q,
        cutoff=0.75,
        n_subsamples=4,
        n_penalties=20,
        random_state=1,
    )
    assert s.coefficient_names == COLS
    for (
        rows,
        chosen,
    ) in zip(s.subsamples, s.selections):
        path = penalty_path(
            CoxPH.fit,
            x[rows],
            Z.iloc[rows],
            c=c[rows],
            l1_ratio=1,
            n_penalties=20,
        )
        union = np.logical_or.accumulate(path.coefficients != 0, axis=0)
        within = union[union.sum(axis=1) <= q]
        np.testing.assert_array_equal(chosen, within[-1])
        assert chosen.sum() <= q
    np.testing.assert_allclose(s.frequencies, s.selections.mean(axis=0))
    np.testing.assert_allclose(s.path_frequencies[-1], s.frequencies)
    # Each covariate's frequency along the path only grows.
    assert np.all(np.diff(s.path_frequencies, axis=0) >= 0)
    assert s.pfer == pytest.approx(float(_bound(3, 7, "0.75", "unimodal", 2)))
    table = s.table()
    assert table["name"].tolist() == COLS
    assert table["selected"].tolist() == [n in s.selected for n in COLS]
    assert "complementary pairs" in repr(s)


def test_halves_use_the_mb_bound():
    x, Z = _simulated()
    s = stability_selection(
        CoxPH.fit,
        x,
        Z,
        q=2,
        cutoff=0.8,
        n_subsamples=5,
        sampling="halves",
        n_penalties=15,
        random_state=4,
    )
    assert s.assumption == "none" and s.n_subsamples == 5
    assert s.pfer == pytest.approx(4 / (0.6 * 10), rel=1e-14)
    assert all(len(r) == 50 for r in s.subsamples)
    with pytest.raises(ValueError, match="complementary pairs only"):
        stability_selection(
            CoxPH.fit,
            x,
            Z,
            q=2,
            cutoff=0.8,
            sampling="halves",
            assumption="unimodal",
        )


def test_noise_is_rarely_stable():
    # Two real effects among 20 covariates: the stable set holds both and
    # no noise covariate, within the bound's expectation of 0.33.
    x, Z = _simulated(seed=8, N=150, p=20)
    s = stability_selection(
        CoxPH.fit,
        x,
        Z,
        q=3,
        cutoff=0.9,
        n_subsamples=20,
        n_penalties=30,
        random_state=8,
    )
    assert s.pfer < 1
    assert s.selected == ["coef_0", "coef_1"]


def test_units_with_several_rows_go_in_together():
    from surpyval.recurrent import ProportionalIntensityHPP

    rng = np.random.default_rng(2)
    units = 30
    i = np.repeat(np.arange(units), 2)
    Zu = rng.normal(size=(units, 4))
    x = np.cumsum(rng.exponential(1.0, size=(units, 2)), axis=1).ravel()
    s = stability_selection(
        ProportionalIntensityHPP.fit,
        x,
        Zu[i],
        i=i,
        q=2,
        cutoff=0.8,
        n_subsamples=4,
        n_penalties=10,
        random_state=3,
    )
    assert [len(u) for u in s.subsamples] == [15] * 4
    assert s.selections.shape == (4, 4)


def test_stability_selection_refusals():
    x, Z = _simulated()
    with pytest.raises(ValueError, match="penalizer"):
        stability_selection(CoxPH.fit, x, Z, q=2, cutoff=0.8, penalizer=1)
    with pytest.raises(ValueError, match="sampling"):
        stability_selection(CoxPH.fit, x, Z, q=2, cutoff=0.8, sampling="x")
    with pytest.raises(ValueError, match="assumption"):
        stability_selection(
            CoxPH.fit, x, Z, q=2, cutoff=0.8, assumption="log-concave"
        )
    with pytest.raises(ValueError, match="r-concave bound holds for compl"):
        stability_selection(
            CoxPH.fit,
            x,
            Z,
            q=2,
            cutoff=0.8,
            sampling="halves",
            assumption="r-concave",
        )
    with pytest.raises(ValueError, match="l1_ratio"):
        stability_selection(CoxPH.fit, x, Z, q=2, cutoff=0.8, l1_ratio=0)
    with pytest.raises(ValueError, match="even"):
        stability_selection(CoxPH.fit, x, Z, q=2, cutoff=0.8, n_subsamples=3)
    with pytest.raises(ValueError, match="np.repeat"):
        stability_selection(
            CoxPH.fit, x, Z, n=np.full(100, 2), q=2, cutoff=0.8
        )
    with pytest.raises(ValueError, match="Give two"):
        stability_selection(CoxPH.fit, x, Z, q=2, n_subsamples=2)


# -- the adaptive lasso ------------------------------------------------------


def test_adaptive_lasso_is_the_lasso_on_rescaled_columns():
    x, Z, c = _rossi()
    initial = CoxPH.fit(x, Z, c=c, penalizer=0.0)
    b = initial.params
    lams = [0.05, 0.02, 0.005, 0.001]
    adaptive = penalty_path(
        CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        penalizers=lams,
        adaptive=True,
        standardise=False,
    )
    plain = penalty_path(
        CoxPH.fit,
        x,
        Z * np.abs(b),
        c=c,
        l1_ratio=1,
        penalizers=lams,
        standardise=False,
    )
    np.testing.assert_array_equal(
        adaptive.coefficients == 0, plain.coefficients == 0
    )
    np.testing.assert_allclose(
        adaptive.coefficients, plain.coefficients * np.abs(b), atol=1e-7
    )
    # With a power: the columns times |b|**power.
    squared = penalty_path(
        CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        penalizers=lams,
        adaptive=b,
        adaptive_power=2.0,
        standardise=False,
    )
    plain2 = penalty_path(
        CoxPH.fit,
        x,
        Z * b**2,
        c=c,
        l1_ratio=1,
        penalizers=lams,
        standardise=False,
    )
    np.testing.assert_allclose(
        squared.coefficients, plain2.coefficients * b**2, atol=1e-7
    )


def test_adaptive_lasso_does_not_depend_on_the_units():
    x, Z, c = _rossi()
    standardised = penalty_path(
        CoxPH.fit, x, Z, c=c, l1_ratio=1, n_penalties=8, adaptive=True
    )
    raw = penalty_path(
        CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        n_penalties=8,
        adaptive=True,
        standardise=False,
    )
    np.testing.assert_allclose(
        standardised.penalizers, raw.penalizers, rtol=1e-5
    )
    np.testing.assert_allclose(
        standardised.coefficients, raw.coefficients, atol=1e-6
    )
    # Age in decades instead of years: the same path, age's coefficient
    # times 10.
    decades = Z.assign(age=Z["age"] / 10)
    scaled = penalty_path(
        CoxPH.fit,
        x,
        decades,
        c=c,
        l1_ratio=1,
        penalizers=standardised.penalizers,
        adaptive=True,
    )
    expect = standardised.coefficients.copy()
    expect[:, COLS.index("age")] *= 10
    np.testing.assert_allclose(scaled.coefficients, expect, atol=1e-6)
    assert np.all(standardised.coefficients[0] == 0)


def test_adaptive_initial_estimates_and_refusals():
    x, Z, c = _rossi()
    initial = CoxPH.fit(x, Z, c=c, penalizer=0.0)
    lams = [0.02, 0.005]
    by_true = penalty_path(
        CoxPH.fit, x, Z, c=c, l1_ratio=1, penalizers=lams, adaptive=True
    )
    by_model = penalty_path(
        CoxPH.fit, x, Z, c=c, l1_ratio=1, penalizers=lams, adaptive=initial
    )
    by_array = penalty_path(
        CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        penalizers=lams,
        adaptive=initial.params,
    )
    np.testing.assert_array_equal(by_true.coefficients, by_model.coefficients)
    np.testing.assert_allclose(
        by_true.coefficients, by_array.coefficients, atol=1e-12
    )
    # The weights multiply a penalty factor: 0 leaves prio unpenalised.
    factor = np.ones(len(COLS))
    factor[COLS.index("prio")] = 0
    both = penalty_path(
        CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        n_penalties=3,
        adaptive=True,
        penalty_factor=factor,
    )
    first = both.coefficients[0]
    assert first[COLS.index("prio")] != 0
    assert np.all(np.delete(first, COLS.index("prio")) == 0)
    with pytest.raises(ValueError, match="not 0"):
        penalty_path(
            CoxPH.fit,
            x,
            Z,
            c=c,
            l1_ratio=1,
            penalizers=lams,
            adaptive=np.r_[0.0, initial.params[1:]],
        )
    with pytest.raises(ValueError, match="one initial coefficient"):
        penalty_path(
            CoxPH.fit, x, Z, c=c, l1_ratio=1, penalizers=lams, adaptive=[1.0]
        )
    with pytest.raises(ValueError, match="without a penalty"):
        penalty_path(
            CoxPH.fit,
            x,
            Z,
            c=c,
            l1_ratio=1,
            penalizers=lams,
            adaptive=CoxPH.fit(x, Z, c=c),
        )
    with pytest.raises(ValueError, match="adaptive_power"):
        penalty_path(
            CoxPH.fit,
            x,
            Z,
            c=c,
            l1_ratio=1,
            penalizers=lams,
            adaptive=True,
            adaptive_power=0,
        )
