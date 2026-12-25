"""Case-cohort and Fine-Gray fits that are proven to be the maximum.

Both maximise a partial likelihood whose weights are fixed while the
coefficients are fitted, and none negative, so it is concave as Cox's is,
and its proof is Cox's. Each claim is checked against a second search in 40
digits, over risk sets written out term by term.
"""

import pickle
import warnings

import numpy as np
import pytest

from surpyval import CompetingRisksProportionalHazards, CoxPH, FineGray
from surpyval.serialisation import from_dict
from surpyval.univariate.competing_risks.regression import fine_gray
from surpyval.univariate.regression.proportional_hazards import case_cohort
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

mp = pytest.importorskip("mpmath")

METHODS = (
    "prentice",
    "self-prentice",
    "lin-ying",
    "barlow",
    "borgan-i",
    "borgan-ii",
)


def _cohort(seed, n=36):
    r = np.random.default_rng(seed)
    Z = np.column_stack([r.normal(size=n), r.integers(0, 2, n)])
    a = r.exponential(np.exp(-0.6 * Z[:, 0] + 0.4 * Z[:, 1]))
    b, end = r.exponential(1.5, n), r.uniform(0.5, 3, n)
    x = np.minimum(np.minimum(a, b), end)
    e = np.where(x == end, None, np.where(a < b, "a", "b"))
    return x, Z, e, r


def _case_cohort(seed, method, change=None):
    """A case-cohort sample and its fit: the subcohort is every other unit,
    and the units still alive at the end."""
    x, Z, e, r = _cohort(seed)
    c = (e != "a").astype(int)
    sub = (np.arange(x.size) % 2 == 0) | (x >= np.sort(x)[-6])
    if change is not None:
        Z = change(Z, c)
    keep = sub | (c == 0)
    strata = r.integers(0, 2, x.size)
    size = x.size
    options = {}
    if method.startswith("borgan"):
        size = {k: int(np.sum(strata == k)) for k in (0, 1)}
        options["sampling_strata"] = strata[keep]
    return CoxPH.fit_case_cohort(
        x[keep], Z[keep], sub[keep], size, c=c[keep], method=method, **options
    )


def _highest(terms, start):
    """The maximum of a sum of ``d (z'b - log sum_k w_k exp(z_k'b))`` by
    Newton's method in 40 digits, with its value at ``start``: ``terms``
    holds ``(d, z, w, z_k)``."""
    p = len(start)

    def at(b):
        value, slope, curve = mp.mpf(0), mp.zeros(p, 1), mp.zeros(p, p)
        for d, z, w, rows in terms:
            risk = [
                q * mp.exp(mp.fsum(v * b[k] for k, v in enumerate(row)))
                for q, row in zip(w, rows)
            ]
            total = mp.fsum(risk)
            mean = [
                mp.fsum(q * row[k] for q, row in zip(risk, rows)) / total
                for k in range(p)
            ]
            value += d * (
                mp.fsum(z[k] * b[k] for k in range(p)) - mp.log(total)
            )
            for i in range(p):
                slope[i] += d * (z[i] - mean[i])
                for k in range(p):
                    curve[i, k] += (
                        d
                        * mp.fsum(
                            q * (row[i] - mean[i]) * (row[k] - mean[k])
                            for q, row in zip(risk, rows)
                        )
                        / total
                    )
        return value, slope, curve

    first = at(mp.matrix([mp.mpf(float(v)) for v in start]))[0]
    # From a point of its own, by steps that are halved until they rise
    b = mp.matrix([mp.mpf(float(v)) for v in np.round(start, 1) + 0.1])
    value, slope, curve = at(b)
    for _ in range(60):
        step = mp.lu_solve(curve, slope)
        last = mp.norm(step) < mp.mpf(10) ** -15
        while not last and at(b + step)[0] < value:
            step /= 2
        b += step
        value, slope, curve = at(b)
        if last:
            break
    return first, value


def _exact(values):
    return [mp.mpf(float(v)) for v in np.ravel(values)]


@pytest.mark.parametrize("method", METHODS)
def test_a_case_cohort_fit_is_proven(method, monkeypatch):
    seen = []
    likelihood = case_cohort._likelihood

    def recorded(rows, mean, tie_method):
        seen.append((rows, mean))
        return likelihood(rows, mean, tie_method)

    monkeypatch.setattr(case_cohort, "_likelihood", recorded)
    for seed in range(2):
        seen.clear()
        model = _case_cohort(seed, method)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= 1e-6
        # Self-Prentice's fit, for its variance, comes before Prentice's
        rows, mean = seen[1 if method == "prentice" else 0]
        w = np.broadcast_to(rows["w"], rows["x"].shape)
        with mp.workdps(40):
            Z = [_exact(row) for row in rows["Z"] - mean]
            terms = []
            for j in np.flatnonzero(rows["c"] == 0):
                at_risk = np.flatnonzero(
                    (rows["tl"] < rows["x"][j])
                    & (rows["x"] >= rows["x"][j])
                    & (rows["rho"] > 0)
                )
                terms.append(
                    (
                        mp.mpf(float(w[j])),
                        Z[j],
                        _exact(w[at_risk] * rows["rho"][at_risk]),
                        [Z[k] for k in at_risk],
                    )
                )
            fitted, highest = _highest(terms, model.beta)
            assert highest - fitted <= model.maximum_gap + 1e-15
        # (it is pickled, not saved as a dict: a dict has no place for the
        # design)
        assert pickle.loads(pickle.dumps(model)).maximum_gap == (
            model.maximum_gap
        )


@pytest.mark.parametrize("method", METHODS)
def test_a_case_cohort_fit_without_a_maximum_is_not(method):
    """No case has the covariate: the likelihood rises for ever. The data
    are refused, and a fit made anyway is not called proven."""

    def separated(Z, c):
        return np.column_stack([Z[:, 0], np.where(c == 0, 0, Z[:, 1])])

    fitted = 0
    for seed in range(3):
        with pytest.raises(ValueError):
            _case_cohort(seed, method, separated)
        try:
            with warnings.catch_warnings(), fit_anyway():
                warnings.simplefilter("ignore")
                model = _case_cohort(seed, method, separated)
        except ValueError as refused:
            assert "pseudo-likelihood still rises" in str(refused)
            continue
        assert model.maximum != "verified"
        assert model.maximum_gap is None
        fitted += 1
    assert fitted


def _fine_gray_options(name, x, r):
    if name == "weights":
        return {"w": r.uniform(0.5, 2, x.size)}
    if name == "strata":
        return {"strata": r.integers(0, 2, x.size)}
    if name == "late entry":
        return {"tl": np.where(r.random(x.size) < 0.5, 0.0, 0.3 * x)}
    return {}


@pytest.mark.filterwarnings("ignore:.*events for 2 coefficients")
@pytest.mark.parametrize("name", ["plain", "weights", "strata", "late entry"])
def test_a_fine_gray_fit_is_proven(name):
    for seed in range(2):
        x, Z, e, r = _cohort(seed)
        options = _fine_gray_options(name, x, r)
        model = FineGray.fit(x, Z, e, event="a", **options)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= 1e-6
        # The weights of each risk set, a row for each event time
        data = model._fit_data
        w = np.ones(x.size) if data["w"] is None else data["w"]
        parts = fine_gray._strata_parts(
            data["x"],
            data["c"],
            data["n"] * w,
            data["is_event"],
            data["is_competing"],
            data.get("strata"),
            False,
            data.get("tl"),
        )
        with mp.workdps(40):
            zs = [_exact(row) for row in data["Z"] - data["Z"].mean(axis=0)]
            terms = []
            for part in parts:
                each = fine_gray._risk_set_sums(
                    np.eye(part.rows.size), part.sets
                ).T
                for t, weights in zip(part.sets.times, each):
                    inside = np.flatnonzero(weights)
                    rows = part.rows[inside]
                    died = part.rows[
                        (data["x"][part.rows] == t)
                        & data["is_event"][part.rows]
                    ]
                    for j in died:
                        terms.append(
                            (
                                mp.mpf(float(w[j])),
                                zs[j],
                                _exact(weights[inside] * w[rows]),
                                [zs[k] for k in rows],
                            )
                        )
            fitted, highest = _highest(terms, model.beta)
            assert highest - fitted <= model.maximum_gap + 1e-15
        kept = from_dict(model.to_dict())
        assert (kept.maximum, kept.maximum_gap) == (
            "verified",
            model.maximum_gap,
        )


def test_a_fine_gray_fit_without_a_maximum_is_not():
    x, Z, e, _ = _cohort(0)
    Z[e == "a", 1] = 0
    with pytest.raises(NoFiniteMaximumError):
        FineGray.fit(x, Z, e, event="a")
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = FineGray.fit(x, Z, e, event="a")
    assert model.maximum == "no finite maximum"
    assert model.maximum_gap is None


def test_nothing_to_estimate_is_the_maximum():
    x, Z, e, _ = _cohort(0)
    with pytest.warns(UserWarning, match="does not depend"):
        model = FineGray.fit(x, np.ones((x.size, 1)), e, event="a")
    assert (model.maximum, model.maximum_gap) == ("verified", 0.0)


def test_the_causes_together_are_proven_where_each_is():
    x, Z, e, _ = _cohort(1)
    model = CompetingRisksProportionalHazards.fit(x, Z, e, model="Fine-Gray")
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
