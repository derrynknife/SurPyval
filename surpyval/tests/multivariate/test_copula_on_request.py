"""The slower proofs of a fitted copula, on request
(``copula._on_request.check``)."""

import numpy as np
import pytest

import surpyval as surv
from surpyval.multivariate import (
    Clayton,
    CopulaRegression,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    StudentT,
)
from surpyval.multivariate.parametric.copula import _proof
from surpyval.multivariate.parametric.copula._on_request import check
from surpyval.utils.maximum_proof import PROVEN_WITHIN

W = surv.Weibull
MARGINS = [W.from_params([10 * (d + 1), 2]) for d in range(3)]


def sample(family, theta, series, rows, stop=None):
    x = np.asarray(
        family.from_params([theta], MARGINS[:series]).random(
            rows, random_state=1
        )
    )
    if stop is None:
        return x, None
    return np.minimum(x, stop), (x > stop).astype(int)


@pytest.mark.parametrize(
    "family, theta",
    [(Clayton, 2.0), (Gumbel, 1.8), (Joe, 1.8), (Frank, 4.0)],
    ids=lambda p: getattr(p, "name", ""),
)
def test_more_series_with_censored_rows(family, theta):
    x, c = sample(family, theta, 3, 40, stop=20.0)
    model = family.fit(x, c=c, margins=MARGINS)
    assert model.maximum == "not proven"
    found = check(model)
    assert found.exists and 0 <= found.short_by < 3 * PROVEN_WITHIN
    assert found.likelier is None


def test_a_proof_the_fit_gave_up_is_done(monkeypatch):
    x, c = sample(Joe, 1.8, 2, 60, stop=15.0)
    monkeypatch.setattr(_proof, "_VALUES", 0)
    monkeypatch.setattr(_proof, "_SPLITS", 0)
    model = Joe.fit(x, c=c, margins=MARGINS[:2])
    assert model.maximum == "not proven"
    assert check(model).short_by < 3 * PROVEN_WITHIN


def test_a_fit_on_the_lower_peak_is_told_of_the_higher():
    class Uniform:
        def ff(self, x):
            return np.asarray(x, dtype=float)

        def df(self, x):
            return np.ones_like(np.asarray(x, dtype=float))

    u = np.array([[0.912, 0.11], [0.64, 0.728]])
    model = Gumbel.fit(u, n=[1, 5], margins=[Uniform(), Uniform()])
    assert check(model).short_by < 3 * PROVEN_WITHIN
    model.params = np.array([1.0])
    found = check(model)
    assert found.short_by is None
    assert found.likelier[0] == pytest.approx(1.466, abs=0.02)


def test_the_others():
    x, _ = sample(Clayton, 2.0, 3, 60)
    found = check(Gaussian.fit(x, margins=[W] * 3))
    assert found.exists and found.short_by < 3 * PROVEN_WITHIN
    pairs = x[:, :2]
    assert check(Independence.fit(pairs, margins=[W, W])).short_by == 0
    together = check(Clayton.fit(pairs, margins=[W, W], how="MLE"))
    assert together.exists and together.short_by is None
    student = check(StudentT.fit(pairs, margins=[W, W]))
    assert student.short_by is None
    assert check(Clayton.from_params([2.0], MARGINS[:2])).exists is None


@pytest.mark.parametrize("family", [Clayton, Frank])
def test_a_regression(family):
    x, _ = sample(Clayton, 2.0, 2, 60)
    load = np.random.default_rng(2).normal(size=(60, 1))
    options = {"copula": family, "margins": [W, W]}
    alone = CopulaRegression.fit(x, how="IFM", **options)
    assert check(alone).short_by < 3 * PROVEN_WITHIN
    follows = CopulaRegression.fit(x, how="IFM", Z_dependence=load, **options)
    found = check(follows)
    if family is Frank:
        assert follows.maximum == "not proven"
        assert found.exists and found.short_by < 3 * PROVEN_WITHIN
    else:
        # (a Clayton's coefficients may run off to independence)
        assert found.exists is None and found.short_by is None
    assert check(CopulaRegression.fit(x, **options)).exists is None
