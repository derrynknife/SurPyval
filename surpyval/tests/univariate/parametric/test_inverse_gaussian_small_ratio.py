"""Quantiles of the inverse Gaussian where ``mu / lam`` is small (#2094).

scipy's ``invgauss.ppf`` and ``isf`` end the whole process, with a C++
exception that no ``except`` catches, where that ratio is below the least
normal float. SurPyval does not ask scipy there. An abort would take the
test run with it, so the extreme values are tried in a process of their own.
"""

import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval import InverseGaussian

EXTREMES = """
import warnings
import numpy as np
from surpyval import InverseGaussian as IG
warnings.simplefilter("ignore")
p = np.array([0, 5e-324, 1e-300, 1e-12, 1e-7, 0.1, 0.5, 0.9, 1 - 1e-10, 1])
ends = np.array([5e-324, 1e-320, 2.3e-308, 1e-200, 1e-20, 1.0, 11.67, 1e20,
                 1e200, 1.7e308])
mu, lam = (v.ravel()[:, None] for v in np.meshgrid(ends, ends))
with np.errstate(all="ignore"):
    modest = (mu / lam < 1e200).ravel()
# (compared, not subtracted: at mu = 1.7e308 several quantiles are past the
# largest float, and infinite)
q, r = IG.qf(p, mu, lam)[modest], IG.isf(p, mu, lam)[modest]
assert np.all(q[:, 1:] >= q[:, :-1])
assert np.all(r[:, 1:] <= r[:, :-1])
for mu in ends[:5]:
    IG.mpp_y_transform(np.array([0.2, 0.7]), mu, 1.0)
assert IG.qf(0.1, 2.3e-308, 11.67) == 2.3e-308
# The one call that ended quantile_cb(0.1, method="lr") on 12 left-truncated
# lives, as that search makes it (the whole bound takes about 30 s):
#   x = [1.307] + [8.0] * 8 + [6.458, 8.0, 7.117]
#   c = [0] + [1] * 8 + [0, 1, 0]
#   tl = [0.303, 0.738, 1.616, 7.2, 7.2, 7.2, 3.525, 6.337, 7.2, 4.304, 7.2,
#         2.725]
least = np.finfo(float).tiny
assert IG.qf(np.array([0.1]), least, 14.673285262421526)[0] == least
print("alive")
"""


def test_no_quantile_ends_the_process():
    done = subprocess.run(
        [sys.executable, "-c", EXTREMES], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split() == ["alive"]


def _reference(p, ratio, upper):
    """``(x / mu - 1) / sqrt(ratio)`` at a tail of ``p``, by mpmath: the
    root ``y`` of ``Phi(-a) - phi(a) M(b) = p`` (the upper tail, ``M``
    Mills' ratio), or of ``Phi(a) + phi(a) M(b) = p``."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        root = mp.sqrt(mp.mpf(ratio))

        def tail(t):
            return mp.erfc(t / mp.sqrt(2)) / 2

        def gap(y):
            w = 1 + root * y
            a, b = y / mp.sqrt(w), (w + 1) / (root * mp.sqrt(w))
            # M(b) for a large b, to 1e-20 of it (b > 1000 here)
            mills = (1 / b - 1 / b**3 + 3 / b**5 - 15 / b**7) / mp.sqrt(
                2 * mp.pi
            )
            extra = mp.exp(-a * a / 2) * mills
            both = tail(a) - extra if upper else tail(-a) + extra
            return mp.log(both) - mp.log(mp.mpf(p))

        z = mp.sqrt(-2 * mp.log(mp.mpf(p)))
        z = z if upper else -z
        y = mp.findroot(gap, (0.8 * z, 0.9 * z), maxsteps=100)
        return float(1 + root * y)


# (either side of the ratio at which the search gives way to the expansion)
@pytest.mark.parametrize(
    "ratio", [1e-6, 1e-10, 1.1e-14, 0.9e-14, 1e-19, 1e-30]
)
@pytest.mark.parametrize("p", [1e-300, 1e-12, 1e-5, 0.1, 0.4])
def test_small_ratio_quantiles_against_mpmath(ratio, p):
    # (at 1e-19 the search gave qf(0.4) as mu / e^2)
    mu, lam = ratio, 1.0
    for f, upper in ((InverseGaussian.qf, False), (InverseGaussian.isf, True)):
        expected = _reference(p, ratio, upper)
        assert_allclose(f(p, mu, lam) / mu, expected, rtol=1e-14)


def test_an_array_of_small_and_ordinary_ratios_is_each_alone():
    mu = np.array([2.3e-308, 10.0, 1e-20, 3.0, 5e-324, 1e-15, 7.0])
    lam = np.array([11.67, 20.0, 1.0, 1e-3, 1.0, 0.09, 7e13])
    for f in (InverseGaussian.qf, InverseGaussian.isf):
        for p in (1e-12, 0.1, 0.5, 0.9, np.array([0, 1, np.nan] + [0.3] * 4)):
            each = np.broadcast_to(p, mu.shape)
            # (to rounding: an array takes its last Newton step together)
            alone = [f(*v) for v in zip(each, mu, lam)]
            assert_allclose(f(p, mu, lam), alone, rtol=1e-14)


def test_ordinary_quantiles_keep_their_digits():
    # as the search gave them before (#2094)
    got = InverseGaussian.qf(np.array([1e-10, 0.1, 0.5, 0.9]), 10, 20)
    assert_allclose(
        got,
        [
            0.43808472438447355,
            3.5698511685306884,
            8.043390412960019,
            18.85995336126527,
        ],
        rtol=1e-15,
    )


@pytest.mark.parametrize(
    "mu, ratio",
    [(1e200, 1.0), (1e300, 1.0), (1e160, 1e-10), (1e-200, 1.0), (1e200, 10.0)],
)
def test_2043_scales_whose_product_leaves_the_range_of_a_float(mu, ratio):
    """``mu`` is the scale: a life over it is the family's at ``mu = 1``.
    Where ``mu lam`` overflowed (or ``mu^2`` did), ``ff`` was 1 and ``qf``
    one number for every probability."""
    p = np.array([1e-10, 0.1, 0.5, 0.9, 1 - 1e-10])
    unit = InverseGaussian.qf(p, 1.0, ratio)
    x = InverseGaussian.qf(p, mu, mu * ratio)
    np.testing.assert_allclose(x / mu, unit, rtol=1e-12)
    for f in ("ff", "sf", "Hf"):
        np.testing.assert_allclose(
            getattr(InverseGaussian, f)(x, mu, mu * ratio),
            getattr(InverseGaussian, f)(unit, 1.0, ratio),
            rtol=1e-10,
        )
    np.testing.assert_allclose(
        InverseGaussian.log_df(x, mu, mu * ratio) + np.log(mu),
        InverseGaussian.log_df(unit, 1.0, ratio),
        rtol=1e-10,
    )
