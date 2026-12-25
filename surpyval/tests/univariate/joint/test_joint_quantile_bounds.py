"""A joint model's bounds on the age by which an item has failed: where its
bounds on the item's survival are 1 - p (#1602). (The likelihood ratio's are
found in the same way, from cb's own, some minutes an end.)"""

import numpy as np
import pytest

from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH

ITEM = {"markers": {0: 2.0, 20: 2.5}, "given": 40}


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng([1602, 71])
    items = []
    for k in range(50):
        start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        end = min(life, 120.0)
        ages = np.arange(0.0, end, 15.0)
        y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        outcome = "observed" if life < 120 else "right_censored"
        items.append(
            ItemLifetime(
                k, **{outcome: end}, markers=dict(zip(ages.tolist(), y))
            )
        )
    return WeibullJointPH.fit(SurpyvalData.from_items(items))


def test_wald_bounds_are_where_the_survival_s_are(model):
    p = [0.1, 0.5]
    got = model.quantile_cb(p, alpha_ci=0.1, **ITEM)
    assert got.shape == (2, 2)
    middle = model.qf(p, **ITEM)
    assert np.all((40 < got[:, 0]) & (got[:, 0] < middle))
    assert np.all(middle < got[:, 1])
    for column in (0, 1):
        sf = model.cb(got[:, column], alpha_ci=0.1, **ITEM)
        assert sf[:, column] == pytest.approx([0.9, 0.5], rel=1e-6)
    lower = model.quantile_cb(0.1, alpha_ci=0.05, bound="lower", **ITEM)
    assert np.shape(lower) == () and lower == pytest.approx(got[0, 0])
    assert np.isnan(model.quantile_cb([0.0, 1.0], **ITEM)).all()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bootstrap_bounds_are_the_refits_ages(model):
    # With 9 refits an 80% interval runs from the least to the greatest of
    # them, and there the survival's own interval has its end at 1 - p.
    how = {"alpha_ci": 0.2, "method": "bootstrap", "n_boot": 9}
    got = model.quantile_cb(0.5, random_state=1, **how, **ITEM)
    for column in (0, 1):
        sf = model.cb(got[column], random_state=1, **how, **ITEM)
        assert sf[column] == pytest.approx(0.5, rel=1e-6)


def test_a_restored_model_has_the_wald_bound_alone(model):
    again = type(model).from_dict(model.to_dict())
    wald = again.quantile_cb(0.1, **ITEM)
    assert wald == pytest.approx(model.quantile_cb(0.1, **ITEM), rel=1e-6)
    with pytest.raises(ValueError, match="quantile_cb"):
        again.quantile_cb(0.1, method="lr", **ITEM)
