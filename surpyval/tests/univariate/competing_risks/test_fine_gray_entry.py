"""Fine-Gray regression with delayed entry (left truncation, ``tl``): the
subdistribution risk sets weighted by the censoring and the entry
distributions (Geskus, 2011). The weights are written out by hand on a
tiny example and rebuilt, row by row, by an independent dense
implementation; the robust variance is checked against the estimator's
own empirical influence function. The checks against R's
``survival::finegray`` are in ``tests/reference/test_fine_gray_entry.py``.
"""

import warnings
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
from scipy.stats import norm

import surpyval as sp
from surpyval import gray_test
from surpyval.univariate.competing_risks import (
    CompetingRisksProportionalHazards,
    FineGray,
)
from surpyval.univariate.competing_risks.regression import fine_gray as fg
from surpyval.univariate.competing_risks.regression.fine_gray import (
    FineGrayModel,
)
from surpyval.utils.ipcw import censoring_survival, entry_distribution
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

CRPH = CompetingRisksProportionalHazards


# -- the weights, by hand ---------------------------------------------------

#: Eight items: entry, time, cause (None censored) and one covariate.
TINY = [
    (0.0, 2.0, "b", 1.0),
    (0.0, 3.0, "a", 0.0),
    (1.0, 4.0, None, 1.0),
    (0.0, 5.0, "a", 1.0),
    (2.5, 6.0, "b", 0.0),
    (3.5, 7.0, "a", 0.0),
    (0.0, 8.0, None, 1.0),
    (4.5, 9.0, "a", 1.0),
]

#: The censoring Kaplan-Meier with delayed entry. At 4 the items at risk
#: (entered before 4, time at least 4) are 3, 4, 5, 6 and 7, one censored:
#: 4/5. At 8 they are 7 and 8: 1/2. So G(t-) is 1 to 4, 4/5 to 8, then 2/5.
G_TO_4, G_TO_8, G_AFTER_8 = F(1), F(4, 5), F(2, 5)

#: The entry distribution. At each of the entry times 1, 2.5, 3.5 and 4.5
#: one item enters and four that entered before are still under
#: observation: each factor is 4/5, and H(t-) is their product over the
#: entry times at or after t.
H_TO_1, H_TO_2_5, H_TO_3_5, H_TO_4_5, H_AFTER = (
    F(4, 5) ** 4,
    F(4, 5) ** 3,
    F(4, 5) ** 2,
    F(4, 5),
    F(1),
)

#: Item 1 fails from "b" at 2, where G(2-) H(2-) = 64/125; item 5 at 6,
#: where it is 4/5. The risk sets at the events of "a" (times 3, 5, 7, 9):
#: an item under observation (tl < t <= x) has weight 1, and items 1 and 5
#: after their failures G(t-) H(t-) over its value at their own time.
_AT_2 = G_TO_4 * H_TO_2_5
_AT_6 = G_TO_8 * H_AFTER
TINY_WEIGHTS = [
    # t = 3: G(3-) H(3-) = 16/25, and item 1 has 5/4
    [G_TO_4 * H_TO_3_5 / _AT_2, 1, 1, 1, 1, 0, 1, 0],
    # t = 5: G(5-) H(5-) = 4/5, and item 1 has 25/16
    [G_TO_8 * H_AFTER / _AT_2, 0, 0, 1, 1, 1, 1, 1],
    # t = 7: item 5 has failed, with weight 1
    [G_TO_8 * H_AFTER / _AT_2, 0, 0, 0, G_TO_8 * H_AFTER / _AT_6, 1, 1, 1],
    # t = 9: G(9-) H(9-) = 2/5: 25/32 and 1/2
    [G_AFTER_8 / _AT_2, 0, 0, 0, G_AFTER_8 / _AT_6, 0, 0, 1],
]


def _tiny():
    tl, x, e, z = (np.array(col, dtype=object) for col in zip(*TINY))
    return (
        x.astype(float),
        z.astype(float)[:, None],
        e,
        tl.astype(float),
    )


def _weights_of(sets):
    """The (event times x rows) weights a ``_RiskSets`` stands for, the
    rows in time order."""
    rows = sets.order.size
    return fg._risk_set_sums(np.eye(rows), sets).T


def test_the_hand_weights_are_what_the_arithmetic_says():
    assert TINY_WEIGHTS[0][0] == F(5, 4)
    assert TINY_WEIGHTS[1][0] == F(25, 16)
    assert TINY_WEIGHTS[3][0] == F(25, 32)
    assert TINY_WEIGHTS[3][4] == F(1, 2)


def test_the_distributions_are_the_ones_written_out_by_hand():
    x, _, e, tl = _tiny()
    censored = np.array([cause is None for cause in e])
    times, G = censoring_survival(x, censored, tl=tl)
    assert_allclose(G[times == 4.0], float(G_TO_8), rtol=1e-15)
    assert_allclose(G[times == 8.0], float(G_AFTER_8), rtol=1e-15)
    times, H = entry_distribution(x, tl)
    assert_array_equal(times, [0.0, 1.0, 2.5, 3.5, 4.5])
    assert_allclose(
        H,
        [float(v) for v in (H_TO_1, H_TO_2_5, H_TO_3_5, H_TO_4_5, H_AFTER)],
        rtol=1e-15,
    )


def test_the_risk_sets_are_the_ones_written_out_by_hand():
    x, _, e, tl = _tiny()
    c = np.array([cause is None for cause in e], dtype=int)
    (part,) = fg._strata_parts(
        x, c, np.ones(x.size), e == "a", e == "b", None, False, tl
    )
    assert_array_equal(part.sets.times, [3.0, 5.0, 7.0, 9.0])
    # (the rows are already in time order)
    assert_array_equal(part.rows, np.arange(x.size))
    assert_allclose(
        _weights_of(part.sets),
        np.array(TINY_WEIGHTS, dtype=float),
        rtol=1e-14,
        atol=1e-15,
    )
    # The transpose: each row's sum of q over the risk sets it is in.
    q = np.array([0.3, 1.1, 0.7, 2.0])
    assert_allclose(
        fg._risk_set_weights(q, part.sets),
        q @ np.array(TINY_WEIGHTS, dtype=float),
        rtol=1e-14,
    )


def test_the_fit_maximises_the_hand_weighted_partial_likelihood():
    x, Z, e, tl = _tiny()
    W = np.array(TINY_WEIGHTS, dtype=float)
    event_rows = [1, 3, 5, 7]

    def neg_ll(b):
        r = np.exp(Z[:, 0] * b[0])
        return -sum(
            Z[i, 0] * b[0] - np.log(W[k] @ r) for k, i in enumerate(event_rows)
        )

    best = minimize(neg_ll, [0.0], method="BFGS", options={"gtol": 1e-12})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (four events)
        model = FineGray.fit(x, Z, e, event="a", tl=tl)
    assert_allclose(model.beta, best.x, rtol=1e-6)
    assert_allclose(model.neg_ll(), best.fun, rtol=1e-10)
    # The Breslow baseline: one event over its weighted risk set.
    increments = 1.0 / (W @ np.exp(Z[:, 0] * model.beta[0]))
    assert_allclose(model._times, [3.0, 5.0, 7.0, 9.0])
    assert_allclose(model._cumhaz, np.cumsum(increments), rtol=1e-10)
    assert model.delayed_entry


# -- an independent dense implementation ------------------------------------


def _dense_weights(x, tl, status, n):
    """The weights of Geskus (2011) by their definition, a loop over
    every time and row (``status`` 1 the cause of interest, 2 another
    cause, 0 censored): the censoring Kaplan-Meier's risk set at ``s`` is
    ``tl < s <= x``, the entry distribution's ``tl <= s < x``."""
    cens = status == 0

    def G_left(t):
        out = 1.0
        for s in np.unique(x[cens]):
            if s < t:
                at_risk = n[(tl < s) & (x >= s)].sum()
                out *= 1.0 - n[(x == s) & cens].sum() / at_risk
        return out

    def H_left(t):
        out = 1.0
        for s in np.unique(tl):
            if s >= t:
                at_risk = n[(tl <= s) & (x > s)].sum()
                out *= 1.0 - n[tl == s].sum() / at_risk
        return out

    times = np.unique(x[status == 1])
    W = np.zeros((times.size, x.size))
    for k, t in enumerate(times):
        for i in range(x.size):
            if tl[i] < t <= x[i]:
                W[k, i] = 1.0
            elif status[i] == 2 and x[i] < t:
                W[k, i] = G_left(t) * H_left(t) / (G_left(x[i]) * H_left(x[i]))
    return times, W


def _dense_fit(x, tl, status, Z, n, groups=None):
    """The coefficients maximising the weighted Breslow partial
    likelihood of the dense weights, summed over the ``groups``."""
    groups = np.zeros(x.size, int) if groups is None else groups
    pieces = []
    for g in np.unique(groups):
        at = groups == g
        pieces.append(
            (x[at], status[at], Z[at], n[at])
            + _dense_weights(x[at], tl[at], status[at], n[at])
        )

    def neg_ll(b):
        out = 0.0
        for xs, ss, Zs, ns, times, W in pieces:
            r = ns * np.exp(Zs @ b)
            for k, t in enumerate(times):
                ev = (xs == t) & (ss == 1)
                out -= ns[ev] @ (Zs[ev] @ b) - ns[ev].sum() * np.log(W[k] @ r)
        return out

    res = minimize(
        neg_ll, np.zeros(Z.shape[1]), method="BFGS", options={"gtol": 1e-10}
    )
    return res.x, res.fun


def _data(seed=11, size=140, ties=True, censoring=True):
    """Competing risks with delayed entry: about half the items enter
    late, with ties among the entries, events and censorings."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.normal(size=size), rng.binomial(1, 0.5, size)])
    t_a = rng.exponential(1 / (0.5 * np.exp(Z @ [0.6, -0.4])))
    t_b = rng.exponential(1 / 0.4, size)
    t_c = rng.uniform(0.2, 6, size) if censoring else np.full(size, np.inf)
    tl = rng.uniform(0, 1.5, size) * (rng.random(size) < 0.7)
    x = np.minimum.reduce([t_a, t_b, t_c])
    if ties:
        x, tl = np.ceil(x * 5) / 5, np.floor(tl * 5) / 5
    else:
        x, tl = x.round(6) + 1e-6, tl.round(6)
    status = np.where(t_c < np.minimum(t_a, t_b), 0, np.where(t_a < t_b, 1, 2))
    keep = x > tl
    e = np.array([None, "a", "b"], dtype=object)[status]
    return x[keep], Z[keep], e[keep], tl[keep], status[keep]


@pytest.mark.parametrize("ties", [False, True])
def test_the_fit_is_the_dense_implementation(ties):
    x, Z, e, tl, status = _data(ties=ties)
    assert (tl >= x.min()).sum() > 30
    n = np.ones(x.size)
    beta, value = _dense_fit(x, tl, status, Z, n)
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    assert_allclose(model.beta, beta, atol=2e-7)
    assert_allclose(model.neg_ll(), value, rtol=1e-10)
    times, W = _dense_weights(x, tl, status, n)
    assert_allclose(model._times, times)
    increments = np.array(
        [
            ((x == t) & (status == 1)).sum() / (W[k] @ np.exp(Z @ model.beta))
            for k, t in enumerate(times)
        ]
    )
    assert_allclose(model._cumhaz, np.cumsum(increments), rtol=1e-9)


def test_counts_weights_and_strata_are_the_dense_implementation():
    x, Z, e, tl, status = _data(seed=12)
    rng = np.random.default_rng(5)
    n = rng.integers(1, 4, x.size).astype(float)
    w = rng.uniform(0.5, 2.0, x.size)
    strata = rng.integers(0, 2, x.size)
    counted = FineGray.fit(x, Z, e, n=n, event="a", tl=tl)
    assert_allclose(
        counted.beta, _dense_fit(x, tl, status, Z, n)[0], atol=2e-7
    )
    weighted = FineGray.fit(x, Z, e, n=n, event="a", tl=tl, w=w)
    assert_allclose(
        weighted.beta, _dense_fit(x, tl, status, Z, n * w)[0], atol=2e-7
    )
    stratified = FineGray.fit(x, Z, e, event="a", tl=tl, strata=strata)
    assert_allclose(
        stratified.beta,
        _dense_fit(x, tl, status, Z, np.ones(x.size), strata)[0],
        atol=2e-7,
    )


def test_the_sums_in_logs_are_the_sums():
    x, Z, e, tl, status = _data()
    (part,) = fg._strata_parts(
        x,
        (status == 0).astype(int),
        np.ones(x.size),
        status == 1,
        status == 2,
        None,
        False,
        tl,
    )
    eta = (Z @ [0.7, -0.3])[part.rows]
    n = np.ones(x.size)
    assert_allclose(
        fg._log_entry_risk_set_sums(eta, n, part.sets),
        np.log(fg._risk_set_sums(np.exp(eta), part.sets)),
        rtol=1e-12,
    )
    # ... far out, where the sums themselves underflow
    far = fg._log_entry_risk_set_sums(eta - 2000.0, n, part.sets)
    assert_allclose(
        far + 2000.0,
        np.log(fg._risk_set_sums(np.exp(eta), part.sets)),
        rtol=1e-12,
    )


def test_the_weighted_risk_sets_give_the_aalen_johansen_estimate():
    # Geskus (2011): in product-limit form, the estimate from the weighted
    # risk sets is the Aalen-Johansen estimate with delayed entry, exactly.
    x, _, e, tl, status = _data(seed=11, size=300, ties=False)
    n = np.ones(x.size)
    (part,) = fg._strata_parts(
        x,
        (status == 0).astype(int),
        n,
        status == 1,
        status == 2,
        None,
        False,
        tl,
    )
    at_risk = fg._risk_set_sums(n, part.sets)
    product_limit = 1 - np.cumprod(1 - part.sets.d / at_risk)
    aalen_johansen = sp.CompetingRisks.fit(x, e, tl=tl)
    assert_allclose(
        product_limit, aalen_johansen.cif(part.sets.times, "a"), rtol=1e-12
    )


# -- metamorphic checks -----------------------------------------------------


def _same_fit(one, other, exact=True, rtol=1e-9):
    check = (
        assert_array_equal
        if exact
        else (lambda a, b: assert_allclose(a, b, rtol=rtol, atol=1e-12))
    )
    check(one.beta, other.beta)
    check(one.covariance(), other.covariance())
    check(one._times, other._times)
    check(one._cumhaz, other._cumhaz)
    check(one.neg_ll(), other.neg_ll())


def test_entries_before_the_first_time_give_the_fit_without_them():
    x, Z, e, tl, _ = _data()
    base = FineGray.fit(x, Z, e, event="a")
    early = np.random.default_rng(0).uniform(0, x.min(), x.size) * 0.999
    for entries in (early, 0.0, np.full(x.size, -np.inf)):
        model = FineGray.fit(x, Z, e, event="a", tl=entries)
        _same_fit(model, base)
        assert not model.delayed_entry
    assert_array_equal(
        CRPH.fit(x, Z, e, tl=early, model="Fine-Gray").betas,
        CRPH.fit(x, Z, e, model="Fine-Gray").betas,
    )


def test_the_entry_code_gives_the_old_fit_for_early_entries():
    # The same data through the entry-adjusted risk sets themselves (not
    # the shortcut that drops early entries): G is the plain Kaplan-Meier,
    # H is 1 from the first time on, and every weight is the old one.
    x, Z, e, _, status = _data()
    c = (status == 0).astype(int)
    n = np.ones(x.size)
    early = np.random.default_rng(0).uniform(0, x.min(), x.size) * 0.999
    args = (x, c, n, status == 1, status == 2, None, False)
    (old,) = fg._strata_parts(*args)
    (new,) = fg._strata_parts(*args, early)
    assert_allclose(_weights_of(new.sets), _weights_of(old.sets), rtol=1e-13)
    old_fit = fg._fit_cause(x, Z, e, c, n, "a")
    new_fit = fg._fit_cause(x, Z, e, c, n, "a", tl=early)
    assert_allclose(new_fit["beta"], old_fit["beta"], rtol=1e-9)
    assert_allclose(new_fit["cov"], old_fit["cov"], rtol=1e-8)


def test_a_count_of_k_is_k_rows():
    x, Z, e, tl, _ = _data()
    n = np.random.default_rng(2).integers(1, 4, x.size)
    counted = FineGray.fit(x, Z, e, n=n, event="a", tl=tl)
    rows = np.repeat(np.arange(x.size), n)
    repeated = FineGray.fit(x[rows], Z[rows], e[rows], event="a", tl=tl[rows])
    _same_fit(counted, repeated, exact=False, rtol=1e-8)
    assert_allclose(
        counted.covariance(robust=False),
        repeated.covariance(robust=False),
        rtol=1e-8,
    )
    query = ([0.5, 1.0, 2.5], [0.3, 1.0])
    assert_allclose(counted.cif(*query), repeated.cif(*query), rtol=1e-9)
    assert_allclose(
        counted.cb(*query, method="wald"),
        repeated.cb(*query, method="wald"),
        rtol=1e-7,
    )


def test_whole_number_weights_give_the_counted_estimates():
    x, Z, e, tl, _ = _data()
    k = np.random.default_rng(3).integers(1, 4, x.size)
    weighted = FineGray.fit(x, Z, e, event="a", tl=tl, w=k.astype(float))
    counted = FineGray.fit(x, Z, e, n=k, event="a", tl=tl)
    assert_allclose(weighted.beta, counted.beta, rtol=1e-9)
    assert_allclose(weighted._cumhaz, counted._cumhaz, rtol=1e-9)
    # A weight of 1 is no weight; scaling every weight changes nothing.
    plain = FineGray.fit(x, Z, e, event="a", tl=tl)
    ones = FineGray.fit(x, Z, e, event="a", tl=tl, w=1.0)
    assert_allclose(ones.beta, plain.beta, rtol=1e-12)
    assert_allclose(ones.covariance(), plain.covariance(), rtol=1e-10)
    scaled = FineGray.fit(x, Z, e, event="a", tl=tl, w=3.0 * k)
    assert_allclose(scaled.beta, weighted.beta, rtol=1e-9)
    assert_allclose(scaled.covariance(), weighted.covariance(), rtol=1e-8)


def test_row_order_and_the_time_unit_do_not_matter():
    x, Z, e, tl, _ = _data()
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    order = np.random.default_rng(4).permutation(x.size)
    shuffled = FineGray.fit(
        x[order], Z[order], e[order], event="a", tl=tl[order]
    )
    _same_fit(model, shuffled, exact=False)
    # x and tl in another unit (exact in binary: times a power of two)
    scaled = FineGray.fit(4.0 * x, Z, e, event="a", tl=4.0 * tl)
    assert_allclose(scaled.beta, model.beta, rtol=1e-10)
    assert_allclose(scaled._times, 4.0 * model._times)
    assert_allclose(scaled._cumhaz, model._cumhaz, rtol=1e-10)


def test_every_way_in_gives_the_same_fit():
    x, Z, e, tl, status = _data()
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    df = pd.DataFrame(
        {"x": x, "e": e, "z0": Z[:, 0], "z1": Z[:, 1], "entry": tl}
    )
    from_df = FineGray.fit_from_df(
        df, "x", "e", Z_cols=["z0", "z1"], tl_col="entry", event="a"
    )
    _same_fit(model, from_df)
    data = sp.SurpyvalData(x, c=(status == 0).astype(int), tl=tl, Z=Z, e=e)
    _same_fit(model, FineGray.fit(data, event="a"))
    both = CRPH.fit(x, Z, e, tl=tl, model="Fine-Gray")
    assert_array_equal(both.betas[0], model.beta)
    assert_array_equal(
        both.betas[1], FineGray.fit(x, Z, e, event="b", tl=tl).beta
    )
    query = ([0.5, 1.0, 2.5], [[0.3, 1.0]])
    assert_array_equal(both.cif(*query, "a"), model.cif(*query))
    from_df = CRPH.fit_from_df(
        df, "x", "e", Z_cols=["z0", "z1"], tl_col="entry", model="Fine-Gray"
    )
    assert_array_equal(from_df.betas, both.betas)


def test_a_vanishing_penalty_is_the_unpenalised_fit():
    x, Z, e, tl, _ = _data()
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    penalised = FineGray.fit(x, Z, e, event="a", tl=tl, penalizer=1e-10)
    assert_allclose(penalised.beta, model.beta, atol=1e-6)
    assert_allclose(penalised._cumhaz, model._cumhaz, rtol=1e-5)
    assert penalised.delayed_entry
    # ... and a real penalty shrinks, on the entry-adjusted risk sets
    shrunk = FineGray.fit(x, Z, e, event="a", tl=tl, penalizer=0.5)
    assert np.all(np.abs(shrunk.beta) < np.abs(model.beta))


# -- the variance -----------------------------------------------------------


def _influence(x, Z, e, tl, query, h=1e-5, **options):
    """Each unit's influence on the coefficients and on ``log Lambda(t |
    z)``, by fits with its weight moved by ``h`` each way: the
    estimator's own empirical influence function."""
    on_beta = np.zeros((x.size, Z.shape[1]))
    on_log_H = np.zeros((x.size, len(query[0])))

    def fit(w):
        m = FineGray.fit(x, Z, e, event="a", tl=tl, w=w, **options)
        return m.beta, np.log(-np.log1p(-m.cif(*query)))

    for i in range(x.size):
        w = np.ones(x.size)
        w[i] = 1 + h
        up = fit(w)
        w[i] = 1 - h
        down = fit(w)
        on_beta[i] = (up[0] - down[0]) / (2 * h)
        on_log_H[i] = (up[1] - down[1]) / (2 * h)
    return on_beta, on_log_H


def _wald_se(model, query):
    lower, upper = model.cb(*query, method="wald").T
    width = np.log(-np.log1p(-upper)) - np.log(-np.log1p(-lower))
    return width / (2 * 1.959963984540054)


def test_the_robust_variance_is_the_empirical_influence_without_censoring():
    # With no censoring the weights hold only the entry distribution, and
    # its term in the sandwich is the exact derivative of the estimate.
    x, Z, e, tl, _ = _data(seed=3, size=110, censoring=False)
    query = (np.array([0.6, 1.0, 2.0]), np.array([0.3, 1.0]))
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    on_beta, on_log_H = _influence(x, Z, e, tl, query)
    assert_allclose(model.covariance(), on_beta.T @ on_beta, rtol=2e-5)
    assert_allclose(
        _wald_se(model, query), np.sqrt((on_log_H**2).sum(0)), rtol=2e-5
    )
    # The term matters: without it the standard errors are others.
    assert not np.allclose(
        model.covariance(), model.covariance(robust=False), rtol=0.02
    )


def test_the_robust_variance_is_the_empirical_influence_with_censoring():
    # The censoring term is Fine and Gray's, the Kaplan-Meier linearised
    # by its Nelson-Aalen increments, O(1/n) from the exact derivative.
    x, Z, e, tl, _ = _data(seed=3, size=110)
    query = (np.array([0.6, 1.0, 2.0]), np.array([0.3, 1.0]))
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    on_beta, on_log_H = _influence(x, Z, e, tl, query)
    assert_allclose(
        model.standard_errors(), np.sqrt((on_beta**2).sum(0)), rtol=2e-3
    )
    assert_allclose(
        _wald_se(model, query), np.sqrt((on_log_H**2).sum(0)), rtol=3e-3
    )


def test_the_clustered_variance_sums_each_clusters_influence():
    x, Z, e, tl, _ = _data(seed=3, size=110, censoring=False)
    cluster = np.arange(x.size) // 3
    query = (np.array([1.0]), np.array([0.3, 1.0]))
    model = FineGray.fit(x, Z, e, event="a", tl=tl, cluster=cluster)
    on_beta, _ = _influence(x, Z, e, tl, query)
    totals = np.zeros((cluster.max() + 1, Z.shape[1]))
    np.add.at(totals, cluster, on_beta)
    assert_allclose(model.covariance(), totals.T @ totals, rtol=2e-5)
    singles = FineGray.fit(
        x, Z, e, event="a", tl=tl, cluster=np.arange(x.size)
    )
    plain = FineGray.fit(x, Z, e, event="a", tl=tl)
    assert_allclose(singles.covariance(), plain.covariance(), rtol=1e-9)


def test_the_stratified_variance_is_the_empirical_influence():
    x, Z, e, tl, _ = _data(seed=6, size=160, censoring=False)
    strata = np.arange(x.size) % 2
    query = (np.array([1.0]), np.array([0.3, 1.0]))
    model = FineGray.fit(x, Z, e, event="a", tl=tl, strata=strata)
    on_beta = np.zeros((x.size, 2))
    h = 1e-5
    for i in range(x.size):
        w = np.ones(x.size)
        w[i] = 1 + h
        up = FineGray.fit(x, Z, e, event="a", tl=tl, w=w, strata=strata)
        w[i] = 1 - h
        down = FineGray.fit(x, Z, e, event="a", tl=tl, w=w, strata=strata)
        on_beta[i] = (up.beta - down.beta) / (2 * h)
    assert_allclose(model.covariance(), on_beta.T @ on_beta, rtol=2e-5)
    # The stratified Wald bound is built (#1641; its influence is checked
    # in test_fine_gray.py): it holds the estimate
    bounds = model.cb(*query, method="wald", stratum=0)
    point = model.cif(*query, stratum=0)
    assert bounds[..., 0] < point < bounds[..., 1]


# -- recovery ---------------------------------------------------------------


def _fine_gray_sample(rng, size, beta, p=0.6):
    """Fine and Gray's (1999) design: the cause of interest has the
    cumulative incidence ``1 - (1 - p (1 - exp(-t)))^exp(beta'Z)``, and
    the other cause an exponential time; entry is 0 for three in ten
    and uniform on (0, 1.2) for the rest, censoring uniform on (0.3,
    4); an item is seen if it is still under observation at its entry."""
    Z = np.column_stack([rng.normal(size=size), rng.binomial(1, 0.5, size)])
    phi = np.exp(Z @ beta)
    u = rng.random(size)
    of_interest = u < 1 - (1 - p) ** phi
    with np.errstate(invalid="ignore", divide="ignore"):
        t_a = -np.log1p(-(1 - (1 - u) ** (1 / phi)) / p)
    t_b = rng.exponential(1 / np.exp(0.3 * Z[:, 1]), size)
    t = np.where(of_interest, t_a, t_b)
    t_c = rng.uniform(0.3, 4.0, size)
    tl = np.where(rng.random(size) < 0.3, 0.0, rng.uniform(0, 1.2, size))
    x = np.minimum(t, t_c)
    e = np.where(t_c < t, None, np.where(of_interest, "a", "b"))
    keep = x > tl
    return x[keep], Z[keep], e[keep].astype(object), tl[keep]


def test_the_fit_recovers_a_known_subdistribution_hazard():
    beta, p = np.array([0.5, -0.5]), 0.6
    rng = np.random.default_rng(20261207)
    x, Z, e, tl = _fine_gray_sample(rng, 6000, beta, p)
    assert 0.3 < np.mean(tl >= x.min()) < 0.7
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    se = model.standard_errors()
    assert np.all(se < 0.06)
    assert np.all(np.abs(model.beta - beta) < 3 * se)
    # Some items enter at 0, so the incidence is from time 0. The truth
    # is within three standard errors of it, as for the coefficients.
    t = np.array([0.5, 1.0, 2.0])
    three_se = 2 * norm.sf(3.0)
    for z in ([0.0, 0.0], [1.0, 1.0]):
        truth = 1 - (1 - p * (1 - np.exp(-t))) ** np.exp(np.dot(z, beta))
        band = model.cb(t, z, method="wald", alpha_ci=three_se)
        assert np.all(band[:, 0] < truth) and np.all(truth < band[:, 1])
        assert np.all(band[:, 1] - band[:, 0] < 0.2)
    # Ignoring the entries (every item taken as there from 0) is biased:
    # the late entrants are those that lasted.
    naive = FineGray.fit(x, Z, e, event="a")
    truth = 1 - (1 - p * (1 - np.exp(-1.0)))
    assert naive.cif(1.0, [0.0, 0.0]) < truth - 0.05


# -- bounds, serialisation, refusals ----------------------------------------


def test_the_bootstrap_and_wald_bounds_bracket_the_incidence():
    x, Z, e, tl, _ = _data(size=200)
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    query = ([0.6, 1.0, 2.0], [0.3, 1.0])
    point = model.cif(*query)
    boot = model.cb(*query, n_boot=120, random_state=7)
    again = model.cb(*query, n_boot=120, random_state=7)
    assert_array_equal(boot, again)
    wald = model.cb(*query, method="wald")
    for band in (boot, wald):
        assert np.all(band[:, 0] < point) and np.all(point < band[:, 1])
    # Two methods for one uncertainty: widths within a third of each other
    assert_allclose(
        boot[:, 1] - boot[:, 0], wald[:, 1] - wald[:, 0], rtol=0.33
    )
    assert_allclose(
        model.cb(*query, on="sf", method="wald"), 1 - wald[:, ::-1]
    )
    with pytest.raises(ValueError, match="method='bootstrap'"):
        model.cb(*query, method="lr")


def test_the_bootstrap_resamples_the_entries_with_their_rows():
    # A fit whose entries are dropped from its data bootstraps the fit
    # without them: another band.
    x, Z, e, tl, _ = _data(size=200)
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    query = ([1.0], [0.3, 1.0])
    with_entry = model.cb(*query, n_boot=60, random_state=3)
    model._fit_data = dict(model._fit_data, tl=None)
    without = model.cb(*query, n_boot=60, random_state=3)
    assert not np.allclose(with_entry, without)


def test_a_restored_model_predicts_the_same():
    x, Z, e, tl, _ = _data()
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    restored = FineGrayModel.from_dict(model.to_dict())
    query = ([0.6, 1.0, 2.0], [0.3, 1.0])
    assert_array_equal(restored.cif(*query), model.cif(*query))
    assert_array_equal(restored.covariance(), model.covariance())
    assert restored.delayed_entry
    assert "Delayed entry" in repr(model)
    plain = FineGray.fit(x, Z, e, event="a")
    assert "delayed_entry" not in plain.to_dict()
    assert "Delayed entry" not in repr(plain)


def test_a_separating_covariate_is_found_with_entry():
    x, Z, e, tl, status = _data()
    Z = np.column_stack([Z[:, 0], (status == 1).astype(float)])
    with pytest.raises(NoFiniteMaximumError, match="column 1 of Z runs off"):
        FineGray.fit(x, Z, e, event="a", tl=tl)
    with pytest.warns(UserWarning, match="No finite maximum"), fit_anyway():
        model = FineGray.fit(x, Z, e, event="a", tl=tl)
    assert model.maximum == "no finite maximum"
    assert np.isnan(model.standard_errors()[1])


def test_one_censoring_distribution_for_all_strata_is_refused():
    x, Z, e, tl, _ = _data()
    strata = np.arange(x.size) % 2
    with pytest.raises(ValueError, match="strata_censoring='within'") as info:
        FineGray.fit(
            x,
            Z,
            e,
            event="a",
            tl=tl,
            strata=strata,
            strata_censoring="common",
        )
    assert "tl" in str(info.value)
    # ... but taken where no entry is late
    FineGray.fit(
        x, Z, e, event="a", tl=0.0, strata=strata, strata_censoring="common"
    )


def test_a_gap_in_the_observation_is_refused_saying_what_to_do():
    # Nobody is under observation from time 3, where the last of the
    # first three items is censored, to 4, where the others enter: nothing
    # carries the failure at 1 across it.
    x = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])
    tl = np.array([0.0, 0.0, 0.0, 4.0, 4.0, 4.0])
    e = np.array(["b", "a", None, "a", "b", "a"], dtype=object)
    Z = (np.arange(6.0) % 2)[:, None]
    with pytest.raises(ValueError, match="not defined") as info:
        FineGray.fit(x, Z, e, event="a", tl=tl)
    message = str(info.value)
    assert "`tl`" in message and "across time 3" in message
    assert "CompetingRisksProportionalHazards.fit" in message
    # With no event of interest after the gap, no weight crosses it. (Its one
    # event has the highest covariate, which is refused for that.)
    e = np.array(["b", "a", None, None, "b", None], dtype=object)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        FineGray.fit(x, Z, e, event="a", tl=tl)


def _fits(x, Z, e, **options):
    """The two ways into the Fine-Gray fit, each with the name its
    refusals give the model."""
    return (
        ("FineGray", lambda tl: FineGray.fit(x, Z, e, event="a", tl=tl)),
        (
            "model='Fine-Gray'",
            lambda tl: CRPH.fit(x, Z, e, tl=tl, model="Fine-Gray"),
        ),
    )


def test_an_entry_at_or_after_its_time_is_refused_naming_tl_and_the_rows():
    x, Z, e, tl, _ = _data()
    tl = tl.copy()
    tl[[3, 7]] = x[3], x[7] + 1.0
    for how, fit in _fits(x, Z, e):
        with pytest.raises(ValueError, match="entry at or after") as info:
            fit(tl)
        message = str(info.value)
        assert message.startswith(how) or how in message.split(":")[0]
        assert "`tl`" in message and "`tl < x`" in message
        assert "Got 2 row(s)" in message and "the first row 3 " in message
        assert "correct those rows' tl or x, or drop them" in message
        # ... the same where no other row enters late
        early = np.zeros(x.size)
        early[3] = x[3]
        with pytest.raises(ValueError, match="Got 1 row.s. with an entry"):
            fit(early)


def test_a_tl_of_the_wrong_length_is_refused_with_or_without_late_entry():
    x, Z, e, tl, _ = _data()
    for how, fit in _fits(x, Z, e):
        for entries in (tl[:-1], np.zeros(x.size - 1)):
            with pytest.raises(ValueError, match="entry time.s. for") as info:
                fit(entries)
            message = str(info.value)
            assert how in message and "`tl`" in message
            assert f"{x.size - 1} entry time(s) for {x.size} row(s)" in message


def test_a_missing_entry_time_is_no_entry_with_or_without_late_entry():
    # NaN (or None) in tl reads as -inf: the row was there from the start.
    x, Z, e, tl, _ = _data()
    base = FineGray.fit(x, Z, e, event="a")
    for entries in (
        np.full(x.size, np.nan),
        [None] * x.size,
        np.where(np.arange(x.size) == 5, np.nan, 0.0),
    ):
        _same_fit(FineGray.fit(x, Z, e, event="a", tl=entries), base)
        assert_array_equal(
            CRPH.fit(x, Z, e, tl=entries, model="Fine-Gray").betas,
            CRPH.fit(x, Z, e, model="Fine-Gray").betas,
        )
    # With late entries a missing one is -inf too
    holed = tl.copy()
    holed[[2, 9]] = np.nan
    filled = np.where(np.isnan(holed), -np.inf, holed)
    assert (filled >= x.min()).any()
    _same_fit(
        FineGray.fit(x, Z, e, event="a", tl=holed),
        FineGray.fit(x, Z, e, event="a", tl=filled),
    )
    assert_array_equal(
        CRPH.fit(x, Z, e, tl=holed, model="Fine-Gray").betas,
        CRPH.fit(x, Z, e, tl=filled, model="Fine-Gray").betas,
    )


def test_common_censoring_is_judged_on_the_rows_kept():
    # The only late entrant has a missing covariate and is dropped: the
    # call is the one without it, which strata_censoring="common" takes.
    x, Z, e, _, _ = _data()
    strata = np.arange(x.size) % 2
    tl = np.zeros(x.size)
    last = int(np.argmax(x))
    tl[last] = x[last] / 2
    Z = Z.copy()
    Z[last, 0] = np.nan
    keep = np.arange(x.size) != last
    kw = dict(event="a", strata_censoring="common")
    with pytest.warns(UserWarning):
        model = FineGray.fit(x, Z, e, tl=tl, strata=strata, **kw)
    base = FineGray.fit(x[keep], Z[keep], e[keep], strata=strata[keep], **kw)
    assert not model.delayed_entry
    assert_array_equal(model.beta, base.beta)


@pytest.mark.parametrize("how", ["FineGray", "model='Fine-Gray'"])
def test_a_malformed_tl_is_refused_naming_tl_and_the_model(how):
    x, Z, e, tl, _ = _data()

    def fit(entries):
        if how == "FineGray":
            return FineGray.fit(x, Z, e, event="a", tl=entries)
        return CRPH.fit(x, Z, e, tl=entries, model="Fine-Gray")

    for entries, got in (
        (np.column_stack([tl, x + 1]), "shape"),
        ("a", "'a'"),
        ([["a"]] * x.size, "Got"),
    ):
        with pytest.raises(ValueError, match="`tl`") as info:
            fit(entries)
        message = str(info.value)
        assert how in message and got in message
        assert "one entry time (a number) per row" in message
        assert "Cox" not in message


def test_late_entry_is_judged_on_the_rows_kept():
    # The only late entrant has a missing covariate and is dropped: the
    # fit is the one without entries, however it is reached.
    x, Z, e, _, _ = _data()
    tl = np.zeros(x.size)
    last = int(np.argmax(x))
    tl[last] = x[last] / 2
    assert tl[last] > x.min()
    Z = Z.copy()
    Z[last, 0] = np.nan
    keep = np.arange(x.size) != last
    with pytest.warns(UserWarning):
        one = FineGray.fit(x, Z, e, event="a", tl=tl)
    with pytest.warns(UserWarning):
        both = CRPH.fit(x, Z, e, tl=tl, model="Fine-Gray")
    base = FineGray.fit(x[keep], Z[keep], e[keep], event="a")
    assert not one.delayed_entry
    assert not both._fg_models["a"].delayed_entry
    assert_array_equal(one.beta, base.beta)
    assert_array_equal(both.betas[both.event_idx_map["a"]], base.beta)


def test_the_diagnostics_refuse_entry_saying_what_to_use():
    x, Z, e, tl, _ = _data()
    model = FineGray.fit(x, Z, e, event="a", tl=tl)
    with pytest.raises(ValueError, match="delayed entry") as info:
        model.diagnose()
    assert "summary()" in str(info.value)


def test_grays_test_still_refuses_and_names_the_fine_gray_fit():
    x, Z, e, tl, _ = _data()
    group = (Z[:, 0] > 0).astype(int)
    with pytest.raises(ValueError, match="takes no delayed entry") as info:
        gray_test(x, e, group, "a", tl=tl)
    message = str(info.value)
    assert message.startswith("Gray's test")
    assert "FineGray.fit(" in message and "logrank(" in message
    assert gray_test(x, e, group, "a", tl=0.0) == gray_test(x, e, group, "a")


def test_entry_times_refuse_bools_and_show_what_was_given():
    """Low findings of the review: ``True`` and ``False`` are not entry
    times (they were read as 1 and 0); a long ``tl`` that is not numbers
    is shown shortened, not cut mid-word; and the row an entry is not
    before is shown to the digits that tell the two apart."""
    from surpyval.utils.validation import entry_times

    x = [2.0, 3.0]
    for bad in (
        True,
        [True, False],
        np.array([False, False]),
        [True, 1.0],
        (0.5, np.True_),
    ):
        with pytest.raises(ValueError, match="FineGray takes delayed entry"):
            entry_times(bad, "FineGray", x)
    with pytest.raises(ValueError) as err:
        entry_times(["a"] * 40, "FineGray", [1.0] * 40)
    assert "Got ['a', 'a', 'a', 'a', 'a', 'a', ...]." in str(err.value)
    with pytest.raises(ValueError) as err:
        entry_times([0.8000001, 0.1], "FineGray", [0.8, 0.8])
    assert "tl = 0.8000001, x = 0.8" in str(err.value)
    # a row a fit would drop is checked with the rest
    with pytest.raises(ValueError, match="1 row\\(s\\) with an entry at"):
        entry_times([5.0, 0.0], "FineGray", x)
