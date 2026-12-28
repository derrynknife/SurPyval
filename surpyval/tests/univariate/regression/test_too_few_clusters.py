"""A robust covariance over too few clusters, or units (#2500).

The clusters' scores add up to 0 at the estimates, so with no more clusters
than free parameters the sandwich is singular."""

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
def test_no_more_clusters_than_parameters_give_nan_and_the_reason(name, w):
    model = getattr(sp, name).fit(X, Z, **({} if w is None else {"w": w}))
    k = MODELS[name]
    for g in range(1, k + 1):
        cluster = np.arange(8) % g
        given = {"robust": True, "cluster": cluster}
        for ask in (
            lambda: model.robust_covariance(cluster),
            lambda: model.robust_standard_errors(cluster),
            lambda: model.param_cb("coef_0", **given),
            lambda: model.cb([15.0], [1.0], **given),
            lambda: model.quantile_cb(0.1, [1.0], **given),
            lambda: model.summary(**given)["se(coef)"],
        ):
            out, said = _said(ask)
            assert np.all(np.isnan(out))
            assert len(said) == 1
            many = "" if g == 1 else "s"
            assert f"{g} different cluster{many} for {k} param" in said[0]
            assert f"at least {k + 1} are needed" in said[0]
    # ... and one more cluster is enough, the plain ones are as they were
    more, said = _said(
        lambda: model.robust_standard_errors([0, 1, 2, 3, 0, 1, 2, 2])
    )
    assert np.all(more > 0) and not said
    assert np.all(model.standard_errors() > 0)
    assert "too few" not in repr(model)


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


@pytest.mark.parametrize("weights", [False, True])
def test_a_group_in_one_cluster_only_is_named(weights):
    # twelve clinics, and a treatment that one of them alone gives
    rng = np.random.default_rng(2500)
    clinic = np.repeat(np.arange(12), 20)
    load, alone = rng.normal(size=240), (clinic == 11).astype(float)
    x = 50 * np.exp(-0.3 * load) * rng.weibull(1.5, 240)
    given = {"w": rng.uniform(0.3, 3, 240)} if weights else {}
    model = sp.WeibullPH.fit(x, np.c_[load, alone], **given)
    errors, said = _said(lambda: model.robust_standard_errors(clinic))
    assert np.all(errors > 0)
    assert len(said) == 1
    assert "standard error of coef_1 is too small to use" in said[0]
    assert "too few clusters tell of this parameter" in said[0]
    # the others' are those of the clinics without it
    keep = clinic < 11
    given = {"w": given["w"][keep]} if weights else {}
    without = sp.WeibullPH.fit(x[keep], load[keep], **given)
    other = without.robust_standard_errors(clinic[keep])
    np.testing.assert_allclose(errors[2], other[2], rtol=0.15)
    # ... and each unit its own cluster tells of all
    assert not _said(model.robust_standard_errors)[1]
