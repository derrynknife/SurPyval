"""``CauseSpecificAndersenGill``: an Andersen-Gill model per event type.

The fits and the robust standard errors are checked against R in
``surpyval/tests/reference/test_recurrent_cause_cox.py``; here, what the
model is made of (each type the single-type fit), the rules of the
totals, the entry points, saving, simulation and the refusals.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from surpyval import SurpyvalData
from surpyval.recurrent import AndersenGill, CauseSpecificAndersenGill
from surpyval.tests.conformance.registry_fixtures import recurrent_data

# A one-sided bound at this level is the estimate plus one standard error.
ONE_SE = 0.15865525393145707


@pytest.fixture(scope="module")
def data():
    return recurrent_data(True, True)


@pytest.fixture(scope="module")
def fitted(data):
    return CauseSpecificAndersenGill.fit(
        data["x"], data["Z"], i=data["i"], c=data["c"], e=data["e"]
    )


def _alone(data, cause, **options):
    c = np.where((data["c"] == 0) & (data["e"] == cause), 0, 1)
    return AndersenGill.fit(data["x"], data["Z"], i=data["i"], c=c, **options)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_each_type_is_andersen_gill_on_its_own_events(data, ties):
    model = CauseSpecificAndersenGill.fit(
        data["x"],
        data["Z"],
        i=data["i"],
        c=data["c"],
        e=data["e"],
        tie_method=ties,
    )
    assert model.tie_method.lower() == ties
    for cause in model.event_types:
        alone = _alone(data, cause, tie_method=ties)
        np.testing.assert_array_equal(model.models[cause].params, alone.params)
        np.testing.assert_array_equal(
            model.models[cause].covariance(), alone.covariance()
        )
        x = np.array([5.0, 20.0, 50.0])
        np.testing.assert_array_equal(
            model.cif(x, [0.5], cause), alone.cif(x, [0.5])
        )
        np.testing.assert_array_equal(
            model.cif_cb(x, [0.5], cause), alone.cif_cb(x, [0.5])
        )


def test_joint_covariance_has_each_types_block(fitted):
    cov = fitted.covariance()
    sizes = [fitted.models[k].params.size for k in fitted.event_types]
    start = 0
    for cause, size in zip(fitted.event_types, sizes):
        block = cov[start : start + size, start : start + size]
        np.testing.assert_allclose(
            block, fitted.models[cause].covariance(), rtol=1e-10
        )
        start += size
    np.testing.assert_allclose(cov, cov.T)


def test_totals_and_one_type_bounds(data, fitted):
    x = np.array([1.0, 10.0, 30.0, 55.0])
    np.testing.assert_allclose(
        fitted.total_cif(x, [0.5]),
        sum(fitted.cif(x, [0.5], k) for k in fitted.event_types),
    )
    # With one type, the total is that type, bounds and all
    # (type b's events read as times at which nothing happened)
    c = np.where(data["e"] == "b", 1, data["c"])
    single = CauseSpecificAndersenGill.fit(
        data["x"], data["Z"], i=data["i"], c=c, e=data["e"]
    )
    assert single.event_types == ["a"]
    for bound in ("two-sided", "lower", "upper"):
        for bound_type in ("log", "plain"):
            np.testing.assert_allclose(
                single.total_cif_cb(
                    x, [0.5], bound=bound, bound_type=bound_type
                ),
                single.cif_cb(
                    x, [0.5], "a", bound=bound, bound_type=bound_type
                ),
                rtol=1e-12,
            )


def test_total_variance_counts_the_items_shared_histories(fitted):
    # The total's variance is that of the summed influences, not the sum
    # of the types' variances: an item's events of the two types share
    # its history.
    x, z = np.array([30.0]), [1.0]

    def se(curve, bounds):
        return bounds(alpha_ci=ONE_SE, bound="upper", bound_type="plain") - (
            curve
        )

    each = [
        se(
            fitted.cif(x, z, k),
            lambda **kw: fitted.cif_cb(x, z, k, **kw),  # noqa: B023
        )[0]
        for k in fitted.event_types
    ]
    total = se(
        fitted.total_cif(x, z), lambda **kw: fitted.total_cif_cb(x, z, **kw)
    )[0]
    assert total > 0
    assert not np.isclose(total, np.sqrt(np.sum(np.square(each))), rtol=1e-6)


def test_shapes(fitted):
    assert np.ndim(fitted.total_cif(10.0, [0.5])) == 0
    assert fitted.total_cif([10.0, 20.0], [0.5]).shape == (2,)
    assert fitted.total_cif_cb([10.0, 20.0], [0.5]).shape == (2, 2)
    assert fitted.total_cif_cb(10.0, [0.5]).shape == (2,)
    assert fitted.total_cif_cb([10.0, 20.0], [0.5], bound="lower").shape == (
        2,
    )


def test_dataframe_and_surpyval_data_entry(data, fitted):
    df = pd.DataFrame(
        {
            "x": data["x"],
            "i": data["i"],
            "c": data["c"],
            "e": data["e"],
            "load": np.asarray(data["Z"]).ravel(),
        }
    )
    framed = CauseSpecificAndersenGill.fit_from_df(
        df, x_col="x", Z_cols="load", e_col="e", i_col="i", c_col="c"
    )
    assert framed.feature_names == ["load"]
    np.testing.assert_array_equal(framed.covariance(), fitted.covariance())
    assert list(framed.coefficients().index.get_level_values(1)) == [
        "load",
        "load",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sd = SurpyvalData(
            x=data["x"],
            c=data["c"],
            n=data["n"],
            i=list(data["i"]),
            Z=data["Z"],
            e=data["e"],
        )
        from_data = CauseSpecificAndersenGill.fit(sd)
    np.testing.assert_array_equal(from_data.covariance(), fitted.covariance())


def test_start_stop_with_constant_covariates_is_fit(data, fitted):
    order = np.lexsort((data["x"], data["i"]))
    i, x, c = data["i"][order], data["x"][order], data["c"][order]
    e, Z = data["e"][order], np.asarray(data["Z"])[order]
    first = np.r_[True, i[1:] != i[:-1]]
    xl = np.where(first, 0.0, np.r_[0.0, x[:-1]])
    keep = xl < x
    model = CauseSpecificAndersenGill.fit_tvc(
        i[keep], xl[keep], x[keep], c[keep], Z[keep], e=e[keep]
    )
    for k in fitted.event_types:
        np.testing.assert_allclose(
            model.models[k].params, fitted.models[k].params, rtol=1e-12
        )
    np.testing.assert_allclose(
        model.covariance(), fitted.covariance(), rtol=1e-10
    )


def test_round_trip(fitted):
    text = fitted.to_json()
    restored = CauseSpecificAndersenGill.from_json(text)
    assert restored.event_types == fitted.event_types
    x = np.array([5.0, 25.0, 50.0])
    np.testing.assert_allclose(
        restored.total_cif(x, [0.5]), fitted.total_cif(x, [0.5])
    )
    np.testing.assert_allclose(restored.covariance(), fitted.covariance())
    pd.testing.assert_frame_equal(
        restored.coefficients(), fitted.coefficients()
    )
    assert json.loads(text)["model"] == "CauseSpecificAndersenGill"
    for call in (
        lambda: restored.total_cif_cb(x, [0.5]),
        lambda: restored.cif_cb(x, [0.5], "a"),
    ):
        with pytest.raises(ValueError, match="Refit on the data"):
            call()


def test_simulation(fitted):
    draws = fitted.time_terminated_simulation_data(
        50.0, [0.5], items=3, random_state=4
    )
    again = fitted.time_terminated_simulation_data(
        50.0, [0.5], items=3, random_state=4
    )
    np.testing.assert_array_equal(draws.x, again.x)
    assert set(draws.e[draws.c == 0]) <= set(fitted.event_types)
    # The draws refit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        many = fitted.time_terminated_simulation(
            50.0, [0.5], items=3000, random_state=2
        )
    np.testing.assert_allclose(
        many.mcf(np.array([25.0, 50.0])),
        fitted.total_cif(np.array([25.0, 50.0]), [0.5]),
        rtol=0.05,
    )


def test_information_criteria_are_sums(fitted):
    models = [fitted.models[k] for k in fitted.event_types]
    assert np.isclose(fitted.aic(), sum(m.aic() for m in models))
    assert np.isclose(fitted.neg_ll(), sum(m.neg_ll() for m in models))
    n = sum(m.n_events for m in models)
    assert np.isclose(fitted.bic(), 2 * np.log(n) + 2 * fitted.neg_ll())


def test_refusals(data, fitted):
    with pytest.raises(ValueError, match="e .the event type"):
        CauseSpecificAndersenGill.fit(
            data["x"], data["Z"], i=data["i"], c=data["c"]
        )
    with (
        pytest.raises(ValueError, match="no events of any type"),
        pytest.warns(UserWarning, match="no event type"),
    ):
        CauseSpecificAndersenGill.fit(
            data["x"],
            data["Z"],
            i=data["i"],
            c=data["c"],
            e=[None] * len(data["x"]),
        )
    with pytest.raises(ValueError, match="'c'|`c`"):
        CauseSpecificAndersenGill.fit(
            data["x"],
            data["Z"],
            i=data["i"],
            c=np.where(data["c"] == 1, 2, 0),
            e=data["e"],
        )
    with pytest.raises(ValueError, match="Unknown cause"):
        fitted.cif(10.0, [0.5], "zz")
    for call in (
        lambda: fitted.cif_cb(10.0, [0.5], "a", method="bootstrap"),
        lambda: fitted.total_cif_cb(10.0, [0.5], method="lrb"),
    ):
        with pytest.raises(ValueError, match="wald"):
            call()


def test_an_event_without_a_type_warns(data):
    e = data["e"].copy()
    failed = np.flatnonzero(data["c"] == 0)
    e[failed[:2]] = None
    with pytest.warns(UserWarning, match="2 row.s. that end in an event"):
        CauseSpecificAndersenGill.fit(
            data["x"], data["Z"], i=data["i"], c=data["c"], e=e
        )
