"""What ``maximum_exists`` and ``maximum_check()`` say of a regression by
moments or by spacings (``regression._moment_proof``)."""

import copy
import pickle

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _moment_proof as proof
from surpyval.univariate.regression._moment_fit import law_of
from surpyval.utils.theorems import READ, theorems_in

FITTERS = {
    "WeibullAFT": sp.WeibullAFT,
    "WeibullPH": sp.WeibullPH,
    "LogNormalAFT": sp.LogNormalAFT,
    "LogLogisticAFT": sp.AFT(sp.LogLogistic),
}
EVERY = pytest.mark.parametrize(
    "name, how", [(name, how) for name in FITTERS for how in ("MOM", "MPS")]
)
X = np.array([1.0, 3.0, 6.0, 10.0, 4.0, 7.0])
Z = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 2.0])


def _sample(seed):
    rng = np.random.default_rng([2423, seed])
    n, p = int(rng.integers(5, 60)), int(rng.integers(1, 3))
    Z = np.exp(rng.uniform(-3, 3)) * rng.normal(size=(n, p))
    Z += rng.uniform(-3, 3)
    beta = 0.3 * rng.normal(size=p) / Z.std()
    x = np.exp(rng.uniform(-6, 6) + (Z - Z.mean(0)) @ beta)
    x *= rng.weibull(np.exp(rng.uniform(-0.5, 2)), n)
    if seed % 3 == 0:
        x = np.maximum(np.round(x / x.max() * 20), 1)
    return x, Z, rng.integers(1, 4, n)


@pytest.mark.parametrize("seed", range(12))
@EVERY
def test_every_fit_is_proven(name, how, seed):
    x, Z, n = _sample(seed)
    model = FITTERS[name].fit(x, Z, n=n, how=how, center=bool(seed % 2))
    found = model.maximum_check()
    assert (found.status, found.measure) == ("proven", how), found
    assert found.gap <= (1e-16 if how == "MOM" else 1e-6)
    # (by spacings, only of baselines with the same coefficients)
    known = True if how == "MOM" else None
    assert model.maximum_exists is found.maximum_exists is known
    # (a word about the likelihood, which it does not maximise)
    assert (model.maximum, model.maximum_gap) == ("not applicable", None)


@EVERY
def test_the_measure_and_the_theorems_are_named(name, how):
    model = FITTERS[name].fit(X, Z, how=how)
    found = model.maximum_check()
    said = repr(found)
    assert "ikelihood" not in said
    # by spacings only baselines are compared, and it says so
    assert bool(found.region) == (how == "MPS")
    of_some = "the fit is the best of every baseline with these coefficients"
    assert (of_some in said) == (how == "MPS")
    assert ("A best one exists: not known" in said) == (how == "MPS")
    assert ("other coefficients can have" in said) == (how == "MPS")
    # (least squares on the logs: a formula, with no page of its own)
    named = (name, how) != ("LogNormalAFT", "MOM")
    assert bool(found.theorem) == named
    assert bool(found.exists_theorem) == (named and how == "MOM")
    for theorem in (found.theorem, found.exists_theorem):
        assert theorems_in(theorem) <= READ


@pytest.mark.parametrize("name", FITTERS)
def test_other_coefficients_can_space_the_ages_better(name):
    """What the proof by spacings leaves open, on one data set."""
    model = FITTERS[name].fit(X, Z, how="MPS")

    def log_product(params):
        # of the ages brought to covariates of 0
        x = np.exp(np.log(X) + Z * slope(params))
        F = np.sort(model.dist.ff(x, *params[:2]))
        return float(np.sum(np.log(np.diff(np.r_[0.0, F, 1.0]))))

    def slope(params):
        by_hazard = name == "WeibullPH"
        return params[2] / (params[1] if by_hazard else 1.0)

    best = log_product(model.params)
    for i in (0, 1):
        for by in (0.99, 1.01):
            near = np.array(model.params)
            near[i] *= by
            if name == "WeibullPH" and i == 1:
                near[2] *= by  # the same change of the ages
            assert log_product(near) < best
    other = [
        log_product(np.r_[model.params[:2], model.params[2] + by])
        for by in np.linspace(-0.5, 0.5, 201)
    ]
    assert max(other) > best


@pytest.mark.parametrize("in_place", [False, True])
@EVERY
def test_a_model_that_was_changed_is_not_proven(name, how, in_place):
    """It is ``params`` that a model predicts with."""
    model = FITTERS[name].fit(X, Z, how=how)
    before = np.ravel(model.sf(3.0, [[1.0]]))[0]
    for i in range(3):
        moved = copy.deepcopy(model)
        if in_place:
            moved.params[i] *= 1.001
        else:
            moved.params = moved.params * np.where(np.arange(3) == i, 1.001, 1)
        assert np.ravel(moved.sf(3.0, [[1.0]]))[0] != before
        assert moved.maximum_check().status != "proven"
        short = "exists" if how == "MOM" else "not known"
        assert proof.check_moment_fit(moved).status == short
    assert model.maximum_check().status == "proven"


@EVERY
def test_the_theorems_of_the_laws(name, how):
    found = FITTERS[name].fit(X, Z, how=how).maximum_check()
    for by in (found.theorem, found.exists_theorem)[: 1 + (how == "MOM")]:
        # a Weibull's hazards are proportional where its lives are
        # accelerated: the one fit is the other's
        same = "proofs/regressions_by_moments: Theorem 7"
        assert (same in theorems_in(by)) == (name == "WeibullPH")
    if (name, how) == ("LogLogisticAFT", "MOM"):
        # (none exactly where the covariates explain every age)
        needs = "proofs/regressions_by_moments: Theorem 4"
        assert needs in theorems_in(found.exists_theorem)


@EVERY
def test_a_far_covariate_and_a_far_unit(name, how):
    for x, given in ((X * 1e200, Z), (X, 0.1 * Z + 100.0), (X * 1e-200, Z)):
        model = FITTERS[name].fit(x, given, how=how, center=True)
        assert model.maximum_check().status == "proven"


@pytest.mark.filterwarnings("ignore:Covariate column")
@EVERY
def test_a_covariate_that_repeats_another(name, how):
    model = FITTERS[name].fit(X, np.column_stack([Z, 2 * Z]), how=how)
    assert np.isnan(model.phi_params).any()
    assert model.maximum_check().status == "proven"


@EVERY
def test_ages_that_the_covariates_all_but_explain(name, how):
    x = np.exp(1 + 0.5 * Z + 1e-5 * np.array([1, -1, 2, 0, 1, -3]))
    model = FITTERS[name].fit(x, Z, how=how, center=True)
    assert model.maximum_check().status == "proven"


@pytest.mark.parametrize("how", ["MOM", "MPS"])
def test_where_there_is_no_answer(how):
    """Such data are refused: put into a model past the fit."""
    model = sp.WeibullAFT.fit(X, Z, how=how)
    model.data = copy.copy(model.data)
    # (the model keeps its rows in an order of its own)
    model.data.x = np.exp(1.0 + 0.5 * np.asarray(model.data.Z)[:, 0])
    exists = proof.moment_fit_exists(model).exists
    found = proof.check_moment_fit(model)
    if how == "MOM":
        assert exists is found.maximum_exists is False
        assert found.status == "none"
    else:
        assert exists is None and found.status == "not known"


@pytest.mark.parametrize("how", ["MOM", "MPS"])
def test_nothing_is_said_past_the_theorems(how):
    model = sp.WeibullAFT.fit(X, Z, how=how)
    model.data = copy.copy(model.data)
    model.data.c = np.array([0, 0, 1, 0, 0, 0])
    assert proof.moment_fit_exists(model).exists is None
    found = proof.check_moment_fit(model)
    assert found.status == "not known"
    assert "all failed" in found.why


@pytest.mark.parametrize("how", ["MOM", "MPS"])
def test_a_law_of_the_users_own(how):
    class Own(type(sp.Weibull)):
        """Its formula need not be the package's."""

    model = sp.WeibullAFT.fit(X, Z, how=how)
    model.dist = Own("Weibull")
    found = model.maximum_check()
    assert (found.status, found.maximum_exists) == ("not known", None)
    assert proof.moment_fit_exists(model).exists is None
    assert proof.check_moment_fit(model).status == "not known"


@EVERY
def test_kept_and_restored(name, how):
    model = FITTERS[name].fit(X, Z, how=how)
    assert pickle.loads(pickle.dumps(model)).maximum_check().gap is not None
    back = type(model).from_dict(model.to_dict())
    assert back.maximum_exists is (True if how == "MOM" else None)
    found = back.maximum_check()
    # (the proof is made again from the data, and a saved model has none)
    short = "exists" if how == "MOM" else "not known"
    assert (found.status, found.measure) == (short, how)
    assert "saved without the data" in found.why


@EVERY
def test_every_family_that_has_the_method_has_its_theorems(name, how):
    model = FITTERS[name].fit(X, Z, how=how)
    assert law_of(model.model, how) is not None
    assert (proof.family_of(model.dist), how) in proof._THEOREMS
