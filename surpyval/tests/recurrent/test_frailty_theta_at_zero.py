"""Items whose counts differ no more than chance: the frailty's variance is
estimated at 0, the end of its range. It has no Wald interval, and says so
and what has one (it was ``nan`` without a word, and [0, 0] for the joint
model)."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import (
    HPP,
    CauseSpecificFrailty,
    CoxLewis,
    CrowAMSAA,
    JointFrailty,
    RecurrentCoxFrailty,
)

# Eight items with five events each by 60: counts less spread than a Poisson
# process's, whatever the times.
_RNG = np.random.default_rng(5)
ITEM = np.repeat(np.arange(8), 6)
C = np.tile([0, 0, 0, 0, 0, 1], 8)
X = np.concatenate([np.r_[np.sort(_RNG.uniform(1, 59, 5)), 60.0]] * 8)
X = X + np.where(C == 1, 0.0, _RNG.uniform(-0.5, 0.5, X.size))
E = [None if c else "ab"[k % 2] for k, c in enumerate(C)]


def _joint():
    truth = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 1e-9, 0.0)
    return JointFrailty.fit(**truth.random(60, end=15.0, random_state=6))


FITS = {
    "gamma": lambda: CrowAMSAA.fit(X, ITEM, C, frailty="gamma"),
    "lognormal": lambda: CoxLewis.fit(X, ITEM, C, frailty="lognormal"),
    "Cox": lambda: RecurrentCoxFrailty.fit(
        X, Z=(ITEM % 2).astype(float)[:, None], i=ITEM, c=C
    ),
    "causes": lambda: CauseSpecificFrailty.fit(
        X, i=ITEM, c=C, e=E, baseline=HPP
    ),
    "joint": _joint,
}


@pytest.mark.parametrize("name", FITS)
def test_its_wald_bound_is_nan_and_says_why(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FITS[name]()
    assert model.theta == 0
    # (a Cox model's proof is made on request, and the joint model has none)
    proven = name not in ("Cox", "joint")
    assert model.maximum == ("verified" if proven else "not proven")
    for bound, size in (("two-sided", 2), ("lower", 1), ("upper", 1)):
        with pytest.warns(RuntimeWarning, match="method='lr'") as said:
            out = model.param_cb("theta", bound=bound)
        assert len(said) == 1 and said[0].filename == __file__
        assert "'theta'" in str(said[0].message)
        assert "0, is the end of its range" in str(said[0].message)
        assert np.shape(out) == (size,) and np.isnan(out).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = model.param_cb("theta", method="lr")
        # the others are as they were, with theta known
        other = model.parameter_names[0]
        assert np.isfinite(model.param_cb(other)).all()
    assert low == 0 and 0 < high < np.inf


def test_a_theta_that_was_given_is_no_estimate():
    model = RecurrentCoxFrailty.fit(
        X, Z=(ITEM % 2).astype(float)[:, None], i=ITEM, c=C, theta=0.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(model.param_cb("theta")).all()
