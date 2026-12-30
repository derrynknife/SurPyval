"""``Weibull.fit(..., offset=True, solve=True)``: every peak, and the proof
that no offset Weibull with a shape of 1 or more fits better
(``fitters.offset_shapes``, ``_solved_offset``)."""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric.fitters.offset_shapes import (
    SHAPES,
    best_edge,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

X = [12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35]
#: Two peaks (``test_offset_profile``)
TWO = {"x": [10, 11, 17.6, 21.6], "n": [1, 66, 93, 45]}


def _made(rng, left=False):
    """Failures and running units, and units found failed with ``left``."""
    n = int(rng.integers(6, 30))
    x = rng.choice([0, 5, 200.0]) + 10 * rng.weibull(rng.choice([1, 2, 4]), n)
    c = np.where(rng.random(n) < 0.3, 1, 0)
    if left:
        c = np.where(rng.random(n) < 0.2, -1, c)
    c[:3] = 0
    first = x[c == 0].min()
    c[(c == -1) & (x <= first)] = 0
    return np.round(x, 2), c


def test_it_is_the_fit_with_the_proof():
    model = surv.Weibull.fit(X, offset=True, solve=True)
    other = surv.Weibull.fit(X, offset=True)
    np.testing.assert_allclose(model.gamma, other.gamma, atol=1e-4)
    np.testing.assert_allclose(model.params, other.params, rtol=1e-5)
    np.testing.assert_allclose(
        model.covariance(), other.covariance(), rtol=1e-3
    )
    assert model.optimizer == "direct" and model.maximum == "local maximum"
    assert model.solution.best_of == SHAPES
    assert model.solution.exists is False
    assert model.solution.count_optima()[:2] == (1, "exactly")
    said = str(model.solution)
    assert f"The best of        : {SHAPES}, proven" in said
    check = model.maximum_check()
    assert check.status == "proven" and check.region == SHAPES
    assert check.maximum_exists is False and check.gap < 1e-8
    # The slower check says the same of the search's answer
    assert other.maximum_check().region == SHAPES
    assert other.solution.best_of is None


@pytest.mark.parametrize("left", [False, True])
def test_nothing_with_a_shape_of_1_or_more_is_above_it(left):
    """Against searches over the offsets, scales and shapes of 1 or more."""
    rng = np.random.default_rng(1230 + left)
    peaks = none = 0
    for _ in range(12):
        x, c = _made(rng, left)
        data = surv.SurpyvalData(x, c=c)
        first = x[c == 0].min()
        edge = best_edge(surv.Weibull, data)

        def neg_ll(p):
            gap, alpha, more = np.exp(p)
            out = surv.Weibull._neg_ll_func(
                data, alpha, 1 + more, first - gap, 0.0, 1.0
            )
            return out if np.isfinite(out) else 1e10

        with np.errstate(all="ignore"):
            best = -min(
                minimize(neg_ll, p, method="Nelder-Mead").fun
                for p in ([0, 2, 0], [-5, 2, -5], [4, 5, 3.0])
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = surv.Weibull.fit(x, c=c, offset=True, solve=True)
            except NoFiniteMaximumError as refused:
                none += 1
                assert best <= edge.most + 1e-9
                if edge.name == "Exponential":
                    assert "surpyval.Exponential.fit(" in str(refused)
                continue
        peaks += 1
        level = -model.neg_ll()
        assert best <= max(level, edge.most) + 1e-9
        assert (model.solution.best_of == SHAPES) == (level >= edge.most)
    assert peaks and none


def test_every_peak_is_listed_and_kept():
    with pytest.warns(UserWarning, match="gamma = 9.924, alpha = 6.958"):
        model = surv.Weibull.fit(**TWO, offset=True, solve=True)
    assert model.solution.count_optima()[:2] == (2, "exactly")
    other = model.solution.optima[1]
    assert other.gamma == pytest.approx(9.923853, abs=1e-5)
    table = model.solution.compare(at=12)
    there = surv.Weibull.from_params(other.params, gamma=other.gamma)
    assert table.loc["sf(12)", 2] == pytest.approx(float(there.sf(12)))
    there = surv.Weibull._neg_ll_func(
        surv.SurpyvalData(**TWO), *other.params, other.gamma, 0.0, 1.0
    )
    assert table.loc["log_likelihood", 2] == pytest.approx(-there)
    for again in (
        surv.from_dict(model.to_dict()),
        pickle.loads(pickle.dumps(model)),
    ):
        assert again.solution.best_of == SHAPES
        assert again.solution.optima[1].gamma == other.gamma
        assert again.solution.n_optima == 2


def test_the_peaks_of_a_search_are_counted_on_request():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(**TWO, offset=True)
    assert "count_optima() counts them" in str(model.solution)
    with pytest.warns(UserWarning, match="nearly as well"):
        assert model.solution.count_optima()[:2] == (2, "exactly")
    assert len(model.other_peaks) == 1
    one = surv.LogNormal.fit(X, offset=True).solution.count_optima()
    assert one[:2] == (1, "exactly")


def test_a_better_law_at_an_edge_is_named():
    """A peak that an Exponential from the first failure is above."""
    x = [4.96, 5.92, 6.29, 10.1, 13.7, 29.9]
    data = surv.SurpyvalData(x)
    edge = best_edge(surv.Weibull, data)
    exponential = surv.Exponential.fit(x, offset=True)
    assert edge.name == "Exponential"
    np.testing.assert_allclose(edge.most, -exponential.neg_ll(), rtol=1e-12)


def test_weights_do_not_change_what_is_proven():
    """Where units were found failed the best Exponential is a fit, whose
    log-likelihood is stated with the weights as given."""
    x, c = [25.1, 24.8, 16.9, 30, 14.2, 15.2], [0] * 5 + [-1]
    edges = []
    for w in (None, [100.0] * 6, [0.01] * 6):
        data = surv.SurpyvalData(x, c=c, w=w)
        edges.append(best_edge(surv.Weibull, data))
        model = surv.Weibull.fit(x, c=c, w=w, offset=True)
        check = model.maximum_check()
        assert check.status == "peak"
        # (the difference is stated with the weights as given)
        exponential = surv.Exponential.fit(x, c=c, w=w, offset=True)
        higher = model.neg_ll() - exponential.neg_ll()
        said = f"Exponential with an offset is {higher:.3g} higher"
        assert said in check.why
        assert model.solution.best_of is None
    assert {edge.name for edge in edges} == {"Exponential"}
    np.testing.assert_allclose([edge.most for edge in edges], edges[0].most)
    # The refusal, too: here the Gumbel is the better of the two
    x = [10, 30, 38, 42, 44, 46, 47, 48, 49, 50, 30, 45]
    c = [0] * 10 + [-1, -1]
    for w in (None, [0.01] * 12):
        data = surv.SurpyvalData(x, c=c, w=w)
        assert best_edge(surv.Weibull, data).name == "Gumbel"
        with pytest.raises(NoFiniteMaximumError) as refused:
            surv.Weibull.fit(x, c=c, w=w, offset=True, solve=True)
        assert "Exponential" not in str(refused.value)


def test_a_peak_with_a_shape_below_1():
    """Units found failed can put the highest peak there: none with a shape
    of 1 or more is better, and it is not one of them."""
    x = [10.1, 34.5, 40.5, 22.7, 13.2, 37.7, 24.7, 17.4, 14.4, 14.3, 10.4]
    c = [0] * 9 + [-1, -1]
    with pytest.warns(UserWarning, match="a shape \\(beta\\) below 1"):
        model = surv.Weibull.fit(x, c=c, offset=True, solve=True)
    assert model.beta == pytest.approx(0.978, abs=1e-3)
    assert model.solution.best_of is None
    check = model.maximum_check()
    assert check.status == "peak" and "shape below 1 (0.978" in check.why
    edge = best_edge(surv.Weibull, surv.SurpyvalData(x, c=c))
    assert 0 < -model.neg_ll() - edge.most < 1e-3


def test_the_best_gumbel_is_that_of_the_fit():
    x, c = [1, 14, 17, 18, 19, 19.5, 20, 20.2, 21], [0] * 8 + [1]
    edge = best_edge(surv.Weibull, surv.SurpyvalData(x, c=c))
    gumbel = -surv.Gumbel.fit(x, c=c).neg_ll()
    assert edge.name == "Gumbel"
    assert edge.least <= gumbel + 1e-9 and gumbel <= edge.most + 1e-9
    assert edge.most - edge.least < 1e-8


@pytest.mark.parametrize(
    "given",
    [{"tr": 60}, {"tl": 5, "tr": 60}, {"lfp": True}, {"fixed": {"beta": 2.0}}],
    ids=str,
)
def test_it_is_refused_where_no_method_is_known(given):
    with pytest.raises(ValueError, match="no solved method for a Weibull"):
        surv.Weibull.fit(X, offset=True, solve=True, **given)
    with pytest.raises(ValueError, match="no solved method for a Gamma"):
        surv.Gamma.fit(X, offset=True, solve=True)


def test_data_without_a_peak():
    x = [55, 60, 70, 80, 95, 120, 140]
    with pytest.raises(NoFiniteMaximumError, match="Exponential.fit"):
        surv.Weibull.fit(x, offset=True, solve=True)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = surv.Weibull.fit(x, offset=True, solve=True)
    assert model.maximum == "no finite maximum"
    assert model.solution.best_of is None
