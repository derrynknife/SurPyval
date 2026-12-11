"""The bootstrap refits of the Cox model against R (#1637).

R's random draws cannot be matched, so the resamples are fixed, the same
in R and here: resample ``b`` of the ``N = 432`` Rossi units takes, for
``j = 0, ..., N - 1``, the unit ``(j^2 (b + 3) + 7 j + b) mod N``. Each is
refitted by the model's own bootstrap refit (the function its
``method='bootstrap'`` bounds draw from) and by R
(``scripts/reference/reference_r_cox_bootstrap.R``: survival 3.5.8,
R 4.3.3).
"""

import numpy as np
import pytest

from surpyval import CoxPH
from surpyval._bootstrap import Resample
from surpyval.datasets import load_rossi_static

# Printed by scripts/reference/reference_r_cox_bootstrap.R.
COX_BETA = [
    [-0.465235606246, -0.0616757657586, 0.108810265343],
    [-0.786667726485, -0.0721573909547, 0.133175670414],
    [-0.307946860476, -0.0485666619789, 0.101238829093],
    [-0.346954462442, -0.0671053293401, 0.0968931991448],
    [-0.605053577675, -0.0416987937156, 0.00368319140445],
    [-0.44934633948, -0.0784172977723, 0.116899812324],
]
COX_SF = [
    [0.933909323941, 0.796836948918],
    [0.956903283045, 0.846417960816],
    [0.934355207078, 0.744775049567],
    [0.932646912913, 0.796334442373],
    [0.929347191701, 0.768110345492],
    [0.95432510302, 0.83298648503],
]


def _data():
    df = load_rossi_static()
    return df["week"].values.astype(float), 1 - df["arrest"].values, df


def _resample(b, N=432):
    j = np.arange(N)
    rows = (j**2 * (b + 3) + 7 * j + b) % N
    return Resample(np.bincount(rows, minlength=N), rows)


@pytest.mark.parametrize("b", range(6))
def test_cox_refits_are_rs(b):
    x, c, df = _data()
    model = CoxPH.fit(x, df[["fin", "age", "prio"]].values, c=c)
    fit = model._bootstrap_refit(_resample(b))
    np.testing.assert_allclose(fit.params, COX_BETA[b], rtol=1e-7)
    np.testing.assert_allclose(
        fit.sf([20.0, 52.0], [1, 25, 3]), COX_SF[b], rtol=1e-7
    )
