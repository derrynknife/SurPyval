"""A likelihood-ratio bound at a corner of the region and the support.

An additive hazards model's likelihood is defined only where ``H`` and
``h`` are non-negative at the observed points (#828); its likelihood
region is cut off there (#837). A WeibullAH's ``alpha_ci=1e-10`` lower
bound on ``qf(0.95)`` at ``Z = [0, 0.1]`` is where the region's boundary
meets that edge. A search for it ended just outside the region at the
corner, the Newton steps back onto the boundary left the support, and
the bound was taken from the line back to the estimate: 8.148, 8.2886 or
8.6935 with the BLAS thread count and the calls before it, for 7.6717
(#1780).

The references are the profile's crossing of the critical value (the
chi-squared quantile itself), found apart from the package's searches:
with ``H(t | Z) = (t / alpha)^beta + (c . Z) t``, ``qf(0.95) = v`` gives
``alpha`` in closed form, and the least negative log-likelihood over
``(log beta, c0, c1)`` with the support held (Nelder-Mead from 30
starts) crosses at the values below. Each reference's point ``THETA`` is
checked here against that closed form: on the boundary, in the support,
at the reference.

The bound must reach the reference to the search's own resolution
(``_lr_hair``) whatever the BLAS thread count; it is not the same to the
bit across thread counts, where SLSQP's arithmetic differs at a corner
two support constraints meet at nearly the same angle.
"""

import json
import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.stats import chi2

from surpyval._likelihood_ratio.search import _lr_hair
from surpyval.tests.conformance.registry import CASE_BY_NAME

#: (bound, alpha_ci, reference qf(0.95), the point of the region there)
REFERENCES = {
    "two-sided": (
        1e-10,
        7.671670728343864,
        [
            2.9897848782276952,
            1.2078173753111419,
            -0.01978984199103117,
            -0.1633377093711323,
        ],
    ),
    "lower": (
        1e-10,
        7.8000248507917185,
        [
            3.0665238837646887,
            1.2184770006530892,
            -0.01959381678140138,
            -0.15817941867860308,
        ],
    ),
}
P = 0.95
ROW = 4


def _case():
    case = CASE_BY_NAME["WeibullAH"]
    return case, case.data()


def _hazards(theta, x, Z):
    a, b, c0, c1 = theta
    cz = Z @ np.array([c0, c1])
    return (b / a) * (x / a) ** (b - 1) + cz, (x / a) ** b + cz * x


def _neg_ll(theta, data):
    x = np.asarray(data["x"], float)
    Z = np.asarray(data["Z"], float)
    c = np.asarray(data["c"], float)
    n = np.asarray(data["n"], float)
    h, H = _hazards(theta, x, Z)
    return float(np.sum(n * (H - np.where(c == 0, np.log(h), 0.0))))


def _qf(theta, z):
    a, b, c0, c1 = theta
    cz = c0 * z[0] + c1 * z[1]
    target = -math.log(1.0 - P)
    lo, hi = 1e-9, 1e6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (mid / a) ** b + cz * mid < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("bound", sorted(REFERENCES))
def test_each_reference_is_on_the_boundary_in_the_support(bound):
    case, data = _case()
    model = case.fit(data)
    alpha, ref, theta = REFERENCES[bound]
    tail = alpha / 2 if bound == "two-sided" else alpha
    crit = chi2.isf(2 * tail, 1)
    # the closed form is the model's likelihood
    nll_hat = _neg_ll(np.asarray(model.params, float), data)
    assert nll_hat == pytest.approx(float(model.neg_ll()), rel=1e-12)
    # in the support: h and H at the observed points, to rounding
    x = np.asarray(data["x"], float)
    h, H = _hazards(theta, x, np.asarray(data["Z"], float))
    assert min(h.min(), H.min()) > -1e-12
    # on the boundary, at the reference
    deviance = 2.0 * (_neg_ll(theta, data) - nll_hat)
    assert deviance == pytest.approx(crit, abs=1e-8)
    assert _qf(theta, case.Z[ROW]) == pytest.approx(ref, rel=1e-12)


_BOUND = """
import json, sys, warnings
import numpy as np
from surpyval.tests.conformance.registry import CASE_BY_NAME
case = CASE_BY_NAME["WeibullAH"]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model = case.fit(case.data())
out = {}
for bound, alpha in json.loads(sys.argv[1]).items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b = model.quantile_cb(
            np.array([0.95]), case.Z[4:5], method="lr",
            alpha_ci=alpha, bound=bound,
        )
    out[bound] = [
        float(np.ravel(b)[0]),
        [str(w.message) for w in caught],
    ]
print(json.dumps(out))
"""


@pytest.mark.slow
@pytest.mark.parametrize("threads", ["1", "4"])
def test_the_bound_reaches_the_corner_whatever_the_blas_threads(threads):
    env = {
        **os.environ,
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
    }
    asked = {bound: alpha for bound, (alpha, _, _) in REFERENCES.items()}
    run = subprocess.run(
        [sys.executable, "-c", _BOUND, json.dumps(asked)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(run.stdout.strip().splitlines()[-1])
    for bound, (_, ref, _) in REFERENCES.items():
        value, caught = got[bound]
        # (to the search's own resolution, either way: short of the
        # extreme, or past it by the step back onto the boundary)
        assert abs(math.log(value) - math.log(ref)) <= _lr_hair(
            math.log(ref)
        ), (bound, value, ref)
        assert not [w for w in caught if "likelihood-ratio bound" in w]


#: A point of the same region where the survival from 20 to 22 at
#: ``Z = [0, 1.8]`` is 0 in doubles: ``alpha`` at the last observation (an
#: event, 16.977) and ``beta`` 3000, the coefficients fitted with them
#: held. The baseline is then a spike of hazard at that event, and the
#: deviance falls as ``beta`` grows (8.27 at 300, 5.87 at 1000, 3.68 at
#: 3000), below the 0.05 two-sided critical value (3.8415), while
#: ``H(22) - H(20)`` is ``e^777.5``. It falls without limit (-35.6 at
#: ``beta`` 1e12): the likelihood is unbounded along that ridge, and the
#: fit is a local maximum (#1790).
WITNESS = [16.977, 3000.0, 0.09241744978003222, 0.08293555560642418]
WINDOW = (20.0, 2.0, np.array([[0.0, 1.8]]))


def test_the_region_reaches_a_window_survival_of_zero():
    case, data = _case()
    model = case.fit(data)
    nll_hat = _neg_ll(np.asarray(model.params, float), data)
    x = np.asarray(data["x"], float)
    h, H = _hazards(WITNESS, x, np.asarray(data["Z"], float))
    assert min(h.min(), H.min()) >= 0.0
    deviance = 2.0 * (_neg_ll(WITNESS, data) - nll_hat)
    assert deviance < chi2.isf(0.05, 1)
    a, b, c0, c1 = WITNESS
    log_window = b * math.log(22.0 / a) + math.log1p(-((20.0 / 22.0) ** b))
    assert log_window > math.log(746.0)  # exp(-746) is 0 in doubles
    # (and 1.8 c1 * 2 is positive, so H(22) - H(20) only grows)
    assert c1 > 0


@pytest.mark.xfail(
    strict=True,
    reason="#1790: the region's piece along the ridge, beyond a hump of "
    "the deviance (10.4 at beta 100), is not searched: the bound is "
    "2.2e-75, where the witness above is 0",
)
def test_the_window_survival_lower_bound_reaches_zero():
    case, data = _case()
    model = case.fit(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cs_cb(
            *WINDOW, method="lr", alpha_ci=0.05, bound="two-sided"
        )
    assert np.ravel(got)[0] == 0.0, got
