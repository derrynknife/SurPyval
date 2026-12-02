"""The robust variance of a recurrent-event Cox model's cumulative baseline.

The models of :mod:`~surpyval.recurrent.regression.recurrent_cox` are Cox
fits of a layout of each item's rows, so an item contributes several
rows that need not be independent. The coefficients' robust covariance
sums each item's influence on them (Lin and Wei 1989); this module does
the same for the cumulative baseline scaled by the covariates,
:math:`\\hat\\Lambda(t \\mid z) = e^{\\hat\\beta'(z - c)}
\\hat\\Lambda_0(t)`, as Lin, Wei, Yang and Ying (2000) did for the mean
function of the Andersen-Gill model:

.. math::
    \\widehat{\\mathrm{Var}}\\,\\hat\\Lambda(t \\mid z) = \\sum_i
    \\Big( e^{\\hat\\beta'(z - c)} \\big[ \\psi_i(t) + q(t)' D_i \\big]
    \\Big)^2,

the sum over the items (the clusters), :math:`D_i` the item's dfbeta
(the sum of its rows' score residuals times the model-based covariance,
whose outer products make up the coefficients' robust covariance),
:math:`q(t)` the derivative of the curve in the coefficients
(:mod:`~surpyval.univariate.regression.proportional_hazards.
_curve_variance`'s), and :math:`\\psi_i(t)` the derivative of the
baseline in the item's weight with the coefficients held,

.. math::
    \\psi_i(t) = \\sum_{l \\in i} \\sum_{t_j \\le t} \\Big[
    \\frac{dN_l(t_j)}{m_j} \\sum_k \\frac{1}{S_{jk}}
    - r_l \\sum_k \\frac{Y_l(t_j) - f_k\\, dN_l(t_j)}{S_{jk}^2} \\Big],

:math:`S_{jk} = S_0(t_j) - f_k D_0(t_j)` the ``m_j`` risk sums of
event time ``t_j`` (Efron's fractions :math:`f_k = k / m_j`; all 0, so
one sum :math:`S_0`, under Breslow), :math:`r_l` the row's relative risk
and :math:`Y_l(t_j)` whether it is at risk at ``t_j``. Without ties this
is Lin et al.'s :math:`\\int_0^t dM_l(u) / S_0(u)`. The whole is the
infinitesimal jackknife: each item's term is the derivative of the
estimate in that item's weight, which the tests check by refitting with
the weights moved.

For a model with a baseline per event number (a stratum), the baseline
of stratum ``s`` is that of its rows: :math:`\\psi` sums over them only,
while :math:`D_i` is the item's influence on the shared coefficients,
from all of its rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.regression.proportional_hazards._curve_variance import (  # noqa: E501
    curve_components,
)
from surpyval.univariate.regression.proportional_hazards._weighted_cox import (  # noqa: E501
    WeightedCox,
)


def baseline_influence(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray | None,
    Z: npt.NDArray,
    beta: npt.NDArray,
    mean: npt.NDArray,
    center: npt.NDArray,
    tie_method: str,
    t: npt.NDArray,
) -> npt.NDArray:
    """Each row's derivative of the cumulative baseline (at ``center``)
    at the times ``t`` in its weight, the coefficients ``beta`` held:
    one row per data row, one column per time.

    The rows (``x``, ``c``, ``n``, ``tl``, ``Z``) are those of one
    baseline (one stratum). As in ``curve_components``, the sums are of
    ``exp(beta'(Z - mean) - shift)`` and moved to ``center`` at the end.
    """
    x = np.asarray(x, dtype=float)
    n = np.asarray(n, dtype=float)
    tl_arr = np.full(x.shape, -np.inf) if tl is None else np.asarray(tl, float)
    Zc = np.asarray(Z, dtype=float) - mean
    lik = WeightedCox(x, c, n, np.ones_like(n), tl_arr, Zc, tie_method)
    _, risk, shift = lik._shifted_risks(beta)
    r = lik.omega * risk
    S0 = lik._risk_sums(r)
    D0 = lik._death_sums(r)
    k_times = lik.times.size
    a = np.zeros(k_times)  # per death: (1 / m) sum_k 1 / S_jk
    v = np.zeros(k_times)  # per row at risk: wbar sum_k 1 / S_jk^2
    u = np.zeros(k_times)  # per death: wbar sum_k f_k / S_jk^2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for j in range(k_times):
            f = lik._ladders(j)
            den = S0[j] - f * D0[j]
            a[j] = np.sum(1.0 / den) / lik.m[j]
            v[j] = lik.wbar[j] * np.sum(1.0 / den**2)
            u[j] = lik.wbar[j] * np.sum(f / den**2)
    t = np.asarray(t, dtype=float)
    q = np.searchsorted(lik.times, t, side="right")  # times <= t
    V = np.concatenate([[0.0], np.cumsum(v)])
    # At risk at t_j for tl < t_j <= x: the event times first..last-1
    upto = np.minimum(lik.last[:, None], q[None, :])
    start = lik.first[:, None]
    at_risk = np.where(upto > start, V[upto] - V[start], 0.0)
    died = lik.died & (lik.event_index < k_times)
    j_own = np.minimum(lik.event_index, max(k_times - 1, 0))
    own = np.zeros(x.shape)
    if k_times:
        own = np.where(died, a[j_own] + risk * u[j_own], 0.0)
    counted = died[:, None] & (lik.event_index[:, None] < q[None, :])
    psi = np.where(counted, own[:, None], 0.0) - risk[:, None] * at_risk
    log_k = float((center - mean) @ beta) - shift
    with np.errstate(over="ignore", invalid="ignore"):
        return n[:, None] * psi * np.exp(log_k)


def cumulative_hazard_robust_se(
    cox: Any,
    cluster: npt.NDArray,
    t: npt.NDArray,
    rows: npt.NDArray,
    log_risk: npt.NDArray,
    stratum: Any,
) -> npt.NDArray:
    """The robust standard error of ``cox.Hf(t, z, stratum)`` with each
    item a cluster (``cluster``, one label per row of the Cox fit), at
    the times ``t`` paired with the covariate rows ``rows`` (``log_risk``
    their ``beta'(z - center)``)."""
    _, influence, before = cumulative_hazard_influence(
        cox, cluster, t, rows, stratum
    )
    with np.errstate(over="ignore", invalid="ignore"):
        se = np.exp(log_risk) * np.sqrt(np.sum(influence**2, axis=0))
    se = np.where(before, 0.0, se)
    return np.where(np.isnan(t + log_risk), np.nan, se)


def cumulative_hazard_influence(
    cox: Any,
    cluster: npt.NDArray,
    t: npt.NDArray,
    rows: npt.NDArray,
    stratum: Any,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Each item's influence on ``cox.Hf(t, z, stratum)`` divided by
    :math:`e^{\\hat\\beta'(z - c)}`, the term squared and summed in
    :func:`cumulative_hazard_robust_se`: the item labels (the unique
    values of ``cluster``, sorted) and an array of one row per label and
    one column per time in ``t`` (paired with the covariate rows
    ``rows``), with whether each time is before the first event time
    (where the curve and its bounds are 0). Influences of the same items
    on several fits add, which is how a sum of curves fitted to the same
    items gets its robust variance."""
    data = cox._fit_data
    beta = np.asarray(cox._coef(), dtype=float)
    mean = np.asarray(cox._fit_center, dtype=float)
    center = np.asarray(cox._center(), dtype=float)
    tie_method = str(cox.tie_method).lower()
    take = np.ones(np.shape(data["x"]), dtype=bool)
    if cox.is_stratified:
        code = list(cox.strata_labels).index(stratum)
        take = np.asarray(data["strata"]) == code
    tl = data.get("tl")
    columns = (
        np.asarray(data["x"], float)[take],
        np.asarray(data["c"])[take],
        np.asarray(data["n"], float)[take],
        None if tl is None else np.asarray(tl, float)[take],
        np.asarray(data["Z"], float)[take],
    )
    times, which = np.unique(t, return_inverse=True)
    psi = baseline_influence(*columns, beta, mean, center, tie_method, times)
    parts = curve_components(
        columns[0],
        columns[1],
        columns[2],
        None,
        columns[3],
        columns[4],
        beta,
        mean,
        center,
        tie_method,
    )
    # The derivative of the curve in the coefficients, q(t) = (z - c)
    # A(t) - B(t), at each query.
    idx = np.searchsorted(parts["times"], t, side="right") - 1
    before = idx < 0
    at = np.maximum(idx, 0)
    if parts["times"].size:
        A, B = parts["A"][at], parts["B"][at]
        A = np.where(before, 0.0, A)
        B = np.where(before[:, None], 0.0, B)
    else:
        A, B = np.zeros(t.shape), np.zeros((t.size, beta.size))
    qv = (rows - center) * A[:, None] - B
    # Each item's influence on the coefficients (an aliased coefficient,
    # held at 0, has none).
    dfbeta = np.nan_to_num(
        np.asarray(cox.compute_residuals("dfbeta"), dtype=float)
    )
    labels, item = np.unique(np.asarray(cluster), return_inverse=True)
    D = np.zeros((labels.size, beta.size))
    np.add.at(D, item, dfbeta)
    Psi = np.zeros((labels.size, times.size))
    np.add.at(Psi, item[take], psi)
    influence = Psi[:, which] + D @ qv.T  # items x queries
    return labels, np.where(before[None, :], 0.0, influence), before
