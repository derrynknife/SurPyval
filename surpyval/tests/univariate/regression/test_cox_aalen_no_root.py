"""``CoxAalen`` on data for which its estimating equations have no finite
root, or do not determine a coefficient.

With one covariate ``z`` of 0 and 1 the score is a rational function of
``v = e^beta``, which the tests evaluate in ``fractions.Fraction`` from
the definition of the weighted least-squares fit, so whether it is 0
everywhere, or somewhere, does not rest on the fit's own arithmetic.

Where the additive covariates only divide the units into groups, the
equations are the score of a Cox model stratified by group, and a finite
root exists exactly when no combination of the covariates separates the
failures of a group from the units of it at risk: the fit then refuses.
With any other additive covariate, separation does not prove it
(:func:`test_separated_and_yet_a_finite_root`), and the fit searches.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import CoxAalen, CoxPH
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _times_used(x, a, c):
    """The event times before the first at which the units at risk share
    one value of ``a``."""
    used = []
    for t in sorted({t for t, flag in zip(x, c) if flag == 0}):
        if len({b for s, b in zip(x, a) if s >= t}) < 2:
            break
        used.append(t)
    return used


def _score(v, x, a, z, c):
    """The score at ``e^beta = v`` with additive covariate ``a``, exactly:
    over the failures, ``z_i`` less the fitted value at ``a_i`` of the
    regression of ``z`` on ``(1, a)`` over the units at risk, weighted by
    ``v^z``."""
    total = Fraction(0)
    for t in _times_used(x, a, c):
        risk = [j for j in range(len(x)) if x[j] >= t]
        w = {j: Fraction(v) ** z[j] for j in risk}
        s0 = sum(w.values())
        mean_a = sum(w[j] * a[j] for j in risk) / s0
        mean_z = sum(w[j] * z[j] for j in risk) / s0
        saa = sum(w[j] * (a[j] - mean_a) ** 2 for j in risk)
        saz = sum(w[j] * (a[j] - mean_a) * (z[j] - mean_z) for j in risk)
        for i in risk:
            if x[i] == t and c[i] == 0:
                total += z[i] - mean_z - saz / saa * (a[i] - mean_a)
    return total


def _small_samples(count, levels, seed):
    """Random samples of 3 to 7 units with whole-number data."""
    rng = np.random.default_rng(seed)
    made = 0
    while made < count:
        n = int(rng.integers(3, 8))
        x, a = rng.integers(1, n + 1, n), rng.integers(0, levels, n)
        z, c = rng.integers(0, 2, n), (rng.random(n) < 0.5).astype(int)
        design = np.column_stack([np.ones(n), a, z])
        if np.linalg.matrix_rank(design) < 3 or np.all(c == 1):
            continue
        if not _times_used(x, a, c) or len(set(a)) != levels:
            continue
        made += 1
        yield [v.tolist() for v in (x, a, z, c)]


def _fit(x, a, z, c, **options):
    """``(model or the error, the messages of the warnings)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = CoxAalen.fit(
                x, np.column_stack([z, a]), c=c, additive=[1], **options
            )
        except ValueError as error:
            out = error
    return out, [str(w.message) for w in caught]


def _undetermined(x, a, z, c):
    """Whether the score is 0 whatever ``beta``: a rational function whose
    numerator has a degree below 40 on samples of 7, 0 at 40 values."""
    return all(_score(Fraction(k, 7), x, a, z, c) == 0 for k in range(1, 41))


# -- groups: refused, or solved ---------------------------------------------


def test_groups_are_refused_exactly_where_no_root_exists():
    count = dict.fromkeys(["refused", "undetermined", "solved"], 0)
    for x, a, z, c in _small_samples(150, 2, 1):
        gaps = [
            z[i] - z[j]
            for t in _times_used(x, a, c)
            for i in range(len(x))
            for j in range(len(x))
            if x[i] == t and c[i] == 0 and x[j] >= t and a[j] == a[i]
        ]
        out, _ = _fit(x, a, z, c)
        if not any(gaps):
            assert _undetermined(x, a, z, c)
            assert "cannot determine the coefficient" in str(out)
            count["undetermined"] += 1
        elif min(gaps) >= 0 or max(gaps) <= 0:
            # The score keeps one sign
            scores = [_score(v, x, a, z, c) for v in (Fraction(1, 99), 1, 99)]
            assert min(scores) > 0 or max(scores) < 0
            assert isinstance(out, NoFiniteMaximumError), out
            count["refused"] += 1
        else:
            below, above = _bracket(out.beta[0], x, a, z, c)
            assert below > 0 > above
            count["solved"] += 1
    assert min(count.values()) >= 10, count


def _bracket(beta, x, a, z, c, step=1e-5):
    return (
        _score(Fraction(float(np.exp(beta - step))), x, a, z, c),
        _score(Fraction(float(np.exp(beta + step))), x, a, z, c),
    )


@pytest.mark.parametrize("additive", [None, [2]])
def test_groups_agree_with_a_stratified_cox_fit(additive):
    """Several covariates: refused exactly where the Cox fit stratified by
    the additive groups has no finite maximum (Breslow ties), and the same
    coefficients elsewhere."""
    rng = np.random.default_rng(3)
    count = {True: 0, False: 0}
    for _ in range(60):
        n = int(rng.integers(8, 16))
        Z = np.column_stack(
            [rng.integers(0, 3, n), rng.integers(0, 2, n), np.arange(n) % 2]
        ).astype(float)
        x, c = rng.integers(1, 9, n), (rng.random(n) < 0.6).astype(int)
        # (the last columns are additive, and the strata)
        if additive is None:
            Z = Z[:, :2]
        c[np.argmin(x)] = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fit_anyway():
                cox = CoxPH.fit(
                    x,
                    Z[:, :2],
                    c=c,
                    tie_method="breslow",
                    strata=None if additive is None else Z[:, 2],
                )
            if np.any(np.isnan(cox.beta)):
                continue
            if additive is not None and not _all_times_used(x, Z[:, 2], c):
                continue
            none = cox.maximum == "no finite maximum"
            if none:
                with pytest.raises(NoFiniteMaximumError):
                    CoxAalen.fit(x, Z, c=c, additive=additive)
            else:
                model = CoxAalen.fit(x, Z, c=c, additive=additive)
                np.testing.assert_allclose(model.beta, cox.beta, atol=1e-6)
        count[none] += 1
    assert min(count.values()) >= 5, count


def _all_times_used(x, a, c):
    return len(_times_used(x, a, c)) == len(set(x[c == 0]))


def test_a_group_with_no_failure_is_refused_by_name():
    """No unit with ``z = 1`` failed, and the additive covariate is 0/1."""
    x = [2, 3, 5, 6, 7, 8, 9, 9, 9, 9]
    z = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    a = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    c = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    message = (
        r"no finite coefficient for covariate column\(s\) 0 of Z: every "
        r"failure has the lowest value of column 0 among the units at risk "
        r"with the same additive covariates.*additive="
    )
    with pytest.raises(NoFiniteMaximumError, match=message):
        CoxAalen.fit(x, np.c_[z, a], c=c, additive=[1])
    with pytest.raises(NoFiniteMaximumError, match="among the units at risk,"):
        CoxAalen.fit(x, np.c_[z, a], c=c)
    # The advice holds: additive, the same column has a finite effect
    model = CoxAalen.fit(x, np.c_[z, a], c=c, additive=[0])
    assert np.isfinite(model.beta[0]) and np.all(np.isfinite(model.A))


# -- any other additive covariate: searched ----------------------------------


@pytest.mark.parametrize(
    "x, a, z, c, root",
    [
        (
            [1, 3, 6, 7, 5, 2, 4],
            [3, 1, 1, 2, 2, 2, 2],
            [0, 1, 1, 0, 0, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            Fraction(3),
        ),
        (
            [3, 1, 2, 2, 1],
            [2, 2, 0, 1, 1],
            [1, 0, 0, 0, 0],
            [0, 1, 0, 1, 0],
            Fraction(3, 2),
        ),
    ],
)
def test_separated_and_yet_a_finite_root(x, a, z, c, root):
    """Every failure used has the lowest ``z`` at risk, which leaves a Cox
    fit no finite maximum, and yet the score is exactly 0 at a finite
    coefficient, and crosses 0 there: a fitted value of the additive part
    can lie outside the range of ``z``. Refusing here would be wrong."""
    for t in _times_used(x, a, c):
        risk = [z[j] for j in range(len(x)) if x[j] >= t]
        failed = [z[i] for i in range(len(x)) if x[i] == t and c[i] == 0]
        assert max(failed) == min(risk)
    assert _score(root, x, a, z, c) == 0
    assert _score(root / 2, x, a, z, c) > 0 > _score(root * 2, x, a, z, c)
    model, _ = _fit(x, a, z, c)
    np.testing.assert_allclose(model.beta, np.log(float(root)), rtol=1e-8)
    assert model.converged


def test_every_small_sample_ends_in_an_answer_or_says_why():
    """No bare "Singular matrix", and no run-off reported as a root: a fit
    that says nothing has a root of the exact score at its coefficient."""
    count = dict.fromkeys(["undetermined", "ran off", "solved"], 0)
    for x, a, z, c in _small_samples(250, 3, 2):
        out, said = _fit(x, a, z, c)
        if _undetermined(x, a, z, c):
            assert "cannot determine the coefficient" in str(out)
            count["undetermined"] += 1
        elif any("no finite coefficient" in m for m in said):
            assert np.isnan(out.standard_errors()[0]) and not out.converged
            count["ran off"] += 1
        else:
            below, above = _bracket(out.beta[0], x, a, z, c)
            assert below * above < 0, (x, a, z, c)
            count["solved"] += 1
    assert min(count.values()) >= 10, count


@pytest.mark.parametrize("max_iter", [100, 300])
def test_a_run_off_is_said_and_not_blamed_on_the_steps(max_iter):
    rng = np.random.default_rng(1)
    group = np.repeat([0, 1], 15)
    life = np.round(100 * rng.weibull(2.0, 30)) + 1
    life[group == 1] = 999
    x, c = np.minimum(life, 120), (life > 120).astype(int)
    Z = np.column_stack([group, np.round(rng.normal(size=30), 2)])
    message = (
        r"no finite coefficient for covariate column\(s\) 0 of Z \(every "
        r"failure has the lowest value of column 0 among the units at "
        r"risk\).*more steps would not settle it"
    )
    with pytest.warns(UserWarning, match=message) as caught:
        model = CoxAalen.fit(x, Z, c=c, additive=[1], max_iter=max_iter)
    assert not any("Raise max_iter" in str(w.message) for w in caught)
    assert not model.converged
    assert np.all(np.isnan(model.covariance()))
    assert np.all(np.isnan(model.robust_covariance()))
    # The curves are those at the limit, where the group never fails: the
    # rest of the model is the additive fit of the other group.
    other = CoxAalen.fit(
        x[:15], Z[:15, 1:], c=c[:15], additive=[0]
    ).cumulative_coefficients([50, 100])
    np.testing.assert_allclose(
        model.cumulative_coefficients([50, 100]).values,
        other.values,
        rtol=1e-9,
    )
    np.testing.assert_allclose(model.sf([50, 100], Z[-1]), 1.0)


def test_one_failure_two_units_at_risk():
    """The additive covariate tells the two units at risk apart, so
    nothing is left to estimate the other coefficient from."""
    x, c = [5, 6, 7, 8, 9, 10], [1, 1, 1, 1, 0, 1]
    Z = [[0, 1.2], [1, 0.3], [0, 0.4], [1, 0.9], [0, 0.1], [1, 0.7]]
    message = r"cannot determine .* column\(s\) 1 of Z: the additive"
    with pytest.raises(ValueError, match=message):
        CoxAalen.fit(x, Z, c=c, additive=[0])
    # With none additive the two units still give one comparison, of a
    # combination of both columns: the later is named, and the other alone
    # has no finite coefficient.
    message = r"column\(s\) 1 of Z: it does not vary .* beyond a combin"
    with pytest.raises(ValueError, match=message):
        CoxAalen.fit(x, Z, c=c)
    with pytest.raises(NoFiniteMaximumError, match=r"column\(s\) 0 of Z"):
        CoxAalen.fit(x, np.array(Z)[:, :1], c=c)


def test_a_covariate_level_among_the_units_at_risk():
    x, c, z = [1, 2, 3, 4], [1, 1, 0, 0], [[1], [1], [0], [0]]
    message = "does not vary among the units at risk at any failure"
    with pytest.raises(ValueError, match=message):
        CoxAalen.fit(x, z, c=c)


def test_the_bootstrap_takes_a_run_off_at_its_limit():
    """A resample with no failure at z = 1 is a draw of the estimator at
    minus infinity, not at wherever the search stopped."""
    x = np.array([2.0, 3, 5, 7, 9, 4, 8, 9, 9, 9])
    z = np.repeat([0.0, 1.0], 5)
    c = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    model = CoxAalen.fit(x, z[:, None], c=c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.param_cb(
            method="bootstrap", n_boot=60, random_state=1
        )[0]
    assert low == -np.inf and np.isfinite(high)
