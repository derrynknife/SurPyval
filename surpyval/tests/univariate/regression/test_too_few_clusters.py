"""A robust covariance over too few clusters, or units (#2500).

With no more units than parameters the fit follows each unit, and there is
none. A cluster holds many units: its scores are bound by their total only, so
one cluster has none and the number of parameters does not matter."""

import warnings

import numpy as np
import pytest

import surpyval as sp

pytestmark = pytest.mark.filterwarnings("ignore:The weights leave")

X = np.array([12.0, 20, 33, 41, 18, 25, 9, 50])
Z = np.array([0.0, 1, 0, 1, 1, 0, 1, 0])
W = np.array([1.0, 2, 1.5, 1, 1, 0.7, 2, 1])
MODELS = {"WeibullPH": 3, "WeibullAFT": 3, "LogNormalAFT": 3}
MODELS["ExponentialPH"] = 2


def _said(ask):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(ask(), dtype=float)
    return out, [str(w.message) for w in caught]


@pytest.mark.parametrize("w", [None, W], ids=["plain", "weights"])
@pytest.mark.parametrize("name", MODELS)
def test_one_cluster_has_no_robust_standard_error(name, w):
    model = getattr(sp, name).fit(X, Z, **({} if w is None else {"w": w}))
    one = np.zeros(8)
    given = {"robust": True, "cluster": one}
    for ask in (
        lambda: model.robust_covariance(one),
        lambda: model.robust_standard_errors(one),
        lambda: model.param_cb("coef_0", **given),
        lambda: model.cb([15.0], [1.0], **given),
        lambda: model.quantile_cb(0.1, [1.0], **given),
        lambda: model.summary(**given)["se(coef)"],
    ):
        out, said = _said(ask)
        assert np.all(np.isnan(out))
        assert len(said) == 1 and "there is one cluster only" in said[0]
    assert np.all(model.standard_errors() > 0)
    assert "standard errors" not in repr(model)


@pytest.mark.parametrize("name", MODELS)
def test_two_clusters_or_more_are_not_refused_by_the_parameters(name):
    model = getattr(sp, name).fit(X, Z)
    for g in (2, 3, 4):
        out, said = _said(lambda: model.robust_covariance(np.arange(8) % g))
        assert np.all(np.isfinite(out)) and not said
        assert np.all(np.diag(out) > 0)


def test_a_column_for_each_clinic_with_the_clinics_as_clusters():
    # more parameters than clinics, and the sums' only bond is their total
    clinic, load, _, x, _ = _clinics()
    columns = (clinic[:, None] == np.arange(1, 12)).astype(float)
    model = sp.WeibullPH.fit(x, np.c_[load, columns])
    out, said = _said(lambda: model.robust_covariance(clinic))
    assert np.all(np.isfinite(out)) and not said
    # the load's is about that of the fit without the columns
    plain = sp.WeibullPH.fit(x, load[:, None])
    want = plain.robust_standard_errors(clinic)[-1]
    assert 0.5 * want < np.sqrt(out[2, 2]) < 2 * want


@pytest.mark.parametrize("name", MODELS)
def test_no_more_units_than_parameters(name):
    k = MODELS[name]
    model = getattr(sp, name).fit(X[:k], Z[:k])
    for ask in (
        model.robust_covariance,
        lambda: model.param_cb("coef_0", robust=True),
        lambda: model.cb([15.0], [1.0], robust=True),
    ):
        out, said = _said(ask)
        assert np.all(np.isnan(out)) and len(said) == 1
        assert f"{k} different units for {k} parameters" in said[0]
        assert "without robust=" in said[0]
    # what the warning names is there
    assert np.all(model.standard_errors() > 0)


def test_a_fixed_parameter_needs_no_cluster():
    model = sp.WeibullPH.fit(X, Z, fixed={"beta": 2.0})
    errors, said = _said(
        lambda: model.robust_standard_errors([0, 1, 2, 0, 1, 2, 0, 1])
    )
    assert not said
    assert errors[1] == 0 and errors[0] > 0 and errors[2] > 0


def _clinics():
    """Twelve clinics, and a treatment that one of them alone gives."""
    rng = np.random.default_rng(2500)
    clinic = np.repeat(np.arange(12), 20)
    load, alone = rng.normal(size=240), (clinic == 11).astype(float)
    x = 50 * np.exp(-0.3 * load) * rng.weibull(1.5, 240)
    return clinic, load, alone, x, rng.uniform(0.3, 3, 240)


@pytest.mark.parametrize("weights", [False, True])
def test_a_group_in_one_cluster_only_has_no_robust_standard_error(weights):
    clinic, load, alone, x, w = _clinics()
    given = {"w": w} if weights else {}
    model = sp.WeibullPH.fit(x, np.c_[load, alone], **given)
    errors, said = _said(lambda: model.robust_standard_errors(clinic))
    assert np.array_equal(np.isnan(errors), [0, 0, 0, 1])
    assert len(said) == 1
    assert said[0].startswith("coef_1 has no robust standard error (nan)")
    assert "too few clusters tell of this parameter" in said[0]
    robust = {"robust": True, "cluster": clinic}
    for ask in (
        lambda z: model.cb([10.0], [z], **robust),
        lambda z: model.quantile_cb(0.1, [z], **robust),
        lambda z: model.mean_cb([z], **robust),
        lambda z: model.rmst_cb(30.0, [z], **robust),
    ):
        assert np.all(np.isfinite(_said(lambda: ask([0.5, 0.0]))[0]))
        assert np.all(np.isnan(_said(lambda: ask([0.5, 1.0]))[0]))
    out, said = _said(lambda: model.param_cb("coef_1", **robust))
    assert np.all(np.isnan(out)) and len(said) == 1
    table = _said(lambda: model.summary(**robust)["se(coef)"])[0]
    assert np.array_equal(np.isnan(table), np.isnan(errors))
    # each unit its own cluster tells of all, and the plain ones are there
    out, said = _said(model.robust_standard_errors)
    assert np.all(out > 0) and not said
    assert np.all(model.standard_errors() > 0)
    assert "No standard error" not in repr(model)


def test_a_unit_alone_in_its_group_has_no_robust_standard_error():
    _, load, _, x, _ = _clinics()
    model = sp.WeibullPH.fit(x, np.c_[load, np.arange(240) == 7])
    errors, said = _said(model.robust_standard_errors)
    assert np.array_equal(np.isnan(errors), [0, 0, 0, 1])
    assert len(said) == 1 and "one unit alone in its group" in said[0]
    assert np.all(model.standard_errors() > 0)


@pytest.mark.parametrize("columns", ["none", "six more", "each clinic"])
def test_six_clinics_give_the_sandwich_whatever_the_parameters(columns):
    # 3, 9 and 8 parameters: the plain sandwich of the six sums, to the bit
    # of rounding, with the scores by differences of the log-likelihood
    rng = np.random.default_rng(2501)
    clinic = np.repeat(np.arange(6), 60)
    treated = rng.integers(0, 2, 360).astype(float)
    effect = 0.5 + rng.normal(0, 0.5, 6)
    x = 20 * np.exp(-effect[clinic] * treated / 1.5) * rng.weibull(1.5, 360)
    more = {
        "none": np.empty((360, 0)),
        "six more": rng.normal(size=(360, 6)),
        "each clinic": (clinic[:, None] == np.arange(1, 6)).astype(float),
    }[columns]
    Z = np.c_[treated, more]
    model = sp.WeibullPH.fit(x, Z)
    got, said = _said(lambda: model.robust_covariance(clinic))
    assert np.all(np.isfinite(got)) and not said
    p, A = model.params, model.covariance()

    def loglik(q):
        return np.log(model.with_params(q).df(x, Z))

    steps = 1e-5 * np.sqrt(np.diag(A)) * np.eye(len(p))
    scores = np.stack(
        [(loglik(p + s) - loglik(p - s)) / (2 * s.sum()) for s in steps], 1
    )
    sums = np.stack([scores[clinic == g].sum(axis=0) for g in range(6)])
    want = A @ sums.T @ sums @ A
    size = np.sqrt(np.diag(want))
    np.testing.assert_allclose(
        got / size / size[:, None], want / size / size[:, None], atol=1e-3
    )
