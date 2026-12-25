r"""The predicted curves of Cox fits to samples of a cohort, and their
variance: case-cohort and nested case-control.

A cumulative hazard is :math:`\hat H(t \mid z) = e^{\hat\beta' z}
\hat\Lambda(t)`, with :math:`\hat\Lambda` Breslow's baseline on risk sets
weighted to stand for the cohort's, :math:`d\hat\Lambda(s) = d(s) /
S_0(s)`. With :math:`q(t) = z \hat\Lambda(t) - \int_0^t \bar Z\,
d\hat\Lambda`, an error in :math:`\hat\beta` moves :math:`\hat\Lambda(t)
e^{\hat\beta' z}` by :math:`e^{\hat\beta' z} q(t)'` times it, so

.. math::
    \widehat{\mathrm{Var}}\, \hat H(t \mid z) = e^{2 \hat\beta' z}
    \big( q' \Sigma q + 2 q' C(t) + V(t) \big),

:math:`\Sigma` the coefficients' covariance, :math:`V` the variance of the
baseline with the coefficients known and :math:`C` its covariance with
them. The functions here give :math:`\hat\Lambda`, :math:`V`, the integral
in :math:`q` and :math:`C` at each event time (``"A"``, ``"V"``, ``"B"``,
``"C"``), which ``_curve_variance.cumulative_hazard_se`` puts together.

**Case-cohort** (:func:`case_cohort_parts`). In a fit to a whole cohort
:math:`V = \sum d / S_0^2` and :math:`C = 0`. Sampling the subcohort adds
the variance of what its members stand for. Member :math:`i`, at risk with
weight :math:`w_i`, moves the baseline by

.. math::
    g_i(t) = -w_i e^{\hat\beta' Z_i} \sum_{s \le t,\ i \text{ at risk at } s}
    \frac{d(s)}{S_0(s)^2}

(the derivative of :math:`\hat\Lambda(t)` in the log of its weight) and
the coefficients by its (weighted) dfbeta :math:`D_i`. For a simple random
sample of :math:`m` from :math:`M` without replacement the sampling
variance of the sum of the :math:`v_i = q' D_i + g_i` is :math:`(1 - m /
M) \sum_i (v_i - \bar v)^2`. The dfbetas sum to 0 or nearly; the
:math:`g_i` sum to about :math:`-\hat\Lambda(t)`, so the mean matters
(left in, the variance is up to 1.7 times too large). The sum is over the
units sampled to stand for others: the subcohort (Prentice, Self-Prentice,
Borgan I), or its non-cases (Lin-Ying, Borgan II), stratum by stratum for
Borgan's. The part in :math:`q` alone is the one in the fit's own
``covariance()``.

**Nested case-control** (:func:`nested_case_control_parts`). The controls
are drawn afresh at each event time, so each set's error is a new one and
:math:`\hat\beta` and :math:`\hat\Lambda` vary as in a whole cohort:
:math:`V = \sum 1 / S_0^2`, :math:`C = 0` (Borgan, Goldstein and Langholz
1995; Langholz and Borgan 1997). That is for one case a set; where a set
holds several, :func:`_several_cases` adds what they share.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

from ._curve_variance import curve_components
from ._weighted_cox import WeightedCox

Parts = dict[str, npt.NDArray]


def _scaled_risks(
    lik: WeightedCox, beta: npt.NDArray, mean: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, float]:
    """``(r, d / S0^2, k)``: each row's weighted risk and each event
    time's ``d / S0^2``, both on the scale of ``exp(beta'(Z - mean) -
    shift)``, on which nothing overflows, and ``k``, which takes an
    influence on the baseline to that of a unit at ``Z = 0``."""
    _, risk, shift = lik._shifted_risks(beta)
    r = lik.omega * lik.rho * risk
    S0 = lik._risk_sums(r)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        k = float(np.exp(-float(mean @ beta) - shift))
        return r, lik.d_w / S0**2, k


def case_cohort_parts(
    rows: dict,
    beta: npt.NDArray,
    mean: npt.NDArray,
    sampling: list[tuple[npt.NDArray, float]],
    dfbeta: npt.NDArray,
    whole: "tuple[npt.NDArray, npt.NDArray] | None" = None,
    naive: "npt.NDArray | None" = None,
) -> Parts:
    """The running sums of the variance of a case-cohort fit's curves.

    Parameters
    ----------
    rows : dict
        The baseline's rows (``case_cohort._rows``): ``x``, ``c``, ``tl``,
        ``Z``, their weight ``w`` in the risk sums, ``unit``, and
        ``at_risk``, True for the rows that stand for others.
    beta, mean : numpy arrays
        The coefficients, and the covariates' means.
    sampling : list of (units, factor)
        For each sampling stratum, the units who stand for others and the
        factor of their sum of squares about its mean, ``1 - m / M`` (0
        where everyone was taken).
    dfbeta : numpy array
        For each unit, its weighted dfbeta as one who stands for others.
    whole : (dfbeta, divisor), optional
        For a robust variance: each unit's whole weighted dfbeta, and what
        the square of its influence is divided by. The first, model-based
        part ``sum d / S0^2`` is then the sum of these squares.
    naive : numpy array, optional
        For Barlow's variance, the inverse information. The squares of
        ``whole`` hold the sampling variance already, but about 0: only
        the mean's share is taken off. In a very small sample that can
        take off too much, even all, so the variance is held to at least
        that of a fit to a whole cohort (``sum d / S0^2 + q' naive q``),
        or to the squares themselves where they are less.

    Returns
    -------
    dict
        ``times``, ``A``, ``V``, ``B`` and ``C`` (and with ``naive`` what
        the floor needs: the squares' own ``V0`` and ``C0``, and the whole
        cohort's ``V1`` and ``N``). ``V`` is ``nan`` from the
        first death on at which nobody who stands for others is at risk
        (where some of the cohort were not sampled), or that comes after
        all of them in some sampling stratum have left.
    """
    ones = np.ones(rows["x"].shape[0])
    parts = curve_components(
        rows["x"],
        rows["c"],
        ones,
        rows["w"],
        rows["tl"],
        rows["Z"],
        beta,
        mean,
        np.zeros_like(mean),
        "breslow",
    )
    lik = WeightedCox(
        rows["x"],
        rows["c"],
        ones,
        rows["w"],
        rows["tl"],
        rows["Z"] - mean,
        "breslow",
    )
    r, v, k = _scaled_risks(lik, beta, mean)
    S0 = lik._risk_sums(r)
    size = dfbeta.shape[0]
    steps, p = lik.times.size, beta.size
    V = np.zeros(steps) if whole is not None else parts["V"].copy()
    C = np.zeros((steps, p))
    if naive is not None:
        parts.update(V1=parts["V"], N=np.asarray(naive, dtype=float))
        parts.update(V0=np.zeros(steps), C0=np.zeros((steps, p)))
    # Each unit's influence on the baseline by each time, a running sum
    # over its own risk sets: as one who stands for others (g), and whole
    # (f), its own event included.
    g, f = np.zeros(size), np.zeros(size)
    stands, unit = rows["at_risk"], rows["unit"]
    order = np.argsort(lik.event_index[lik.died], kind="stable")
    dead = unit[lik.died][order]
    ends = np.searchsorted(
        lik.event_index[lik.died][order], np.arange(steps + 1)
    )
    sampled = any(factor != 0 for _, factor in sampling)
    # When the last of each stratum's who stand for others leaves
    ends_at = np.full(size, -np.inf)
    np.maximum.at(ends_at, unit[stands], rows["x"][stands])
    last = min((ends_at[u].max() for u, f_ in sampling if f_), default=np.inf)
    lost = False
    for j in range(steps):
        inside = (lik.first <= j) & (j < lik.last)
        standing = inside & stands
        lost = lost or (sampled and not standing.any())
        lost = lost or lik.times[j] > last
        # (a unit has at most one row in a risk set)
        g[unit[standing]] -= r[standing] * v[j] * k
        if whole is not None:
            f[unit[inside]] -= r[inside] * v[j] * k
            f[dead[ends[j] : ends[j + 1]]] += k / S0[j]
            V[j] += np.sum(f**2 / whole[1])
            C[j] += (f / whole[1]) @ whole[0]
            if naive is not None:
                parts["V0"][j], parts["C0"][j] = V[j], C[j]
        for units, factor in sampling:
            if factor:
                values = g[units]
                away = values - values.mean()
                if naive is not None:
                    away = away - values
                    V[j] -= factor * np.sum(away**2)
                else:
                    V[j] += factor * np.sum(away**2)
                C[j] += factor * (away @ dfbeta[units])
        if lost:
            V[j] = np.nan
    parts["V"], parts["C"] = V, C
    return parts


def _chosen_covariance(
    r: npt.NDArray, a: npt.NDArray, b: npt.NDArray, d: int
) -> npt.NDArray:
    """The covariance of the sums of ``a`` (one value a row) and of ``b``
    (a row of values each) over ``d`` of the rows, drawn with a chance
    proportional to the product of their ``r``: the law of which units of a
    matched set are its ``d`` cases. Exact, by the recursion over the rows
    of the sums over all subsets that the exact likelihood uses."""
    r = r / r.max()
    one = np.zeros(d + 1)
    one[0] = 1.0
    A, C = np.zeros(d + 1), np.zeros((d + 1, b.shape[1]))
    AC = np.zeros_like(C)
    for ri, ai, bi in zip(r, a, b):
        AC[1:] += ri * (AC[:-1] + ai * C[:-1] + np.outer(A[:-1], bi))
        AC[1:] += ri * ai * np.outer(one[:-1], bi)
        A[1:] += ri * (A[:-1] + ai * one[:-1])
        C[1:] += ri * (C[:-1] + np.outer(one[:-1], bi))
        one[1:] += ri * one[:-1]
        scale = one.max()
        one, A, C, AC = one / scale, A / scale, C / scale, AC / scale
    return AC[d] / one[d] - A[d] * C[d] / one[d] ** 2


def _several_cases(
    n: float, r: npt.NDArray, dead: npt.NDArray, Z: npt.NDArray
) -> tuple[float, npt.NDArray]:
    r"""What a set of ``d > 1`` cases adds to the variance of the baseline
    beyond :math:`\sum_i 1 / S_{0i}^2`, and to its covariance with the
    score: ``r`` the risks of its rows, ``dead`` its cases, ``n`` the
    number at risk.

    * The cases share their controls, so the error of the set's risk sum
      :math:`S` enters all ``d`` terms at once: :math:`d (d - 1)
      \mathrm{Var}(\bar S) / S^4`. With :math:`f = (n - d + 1) / (m - d +
      1)`, :math:`\bar S` moves by :math:`(f - 1)` times the cases' mean
      risk and by :math:`f` times the sum over the controls, a random
      sample of the ``n - d`` others.
    * A unit counts once as another case and ``f`` times otherwise, so the
      hazard depends on which of the set's units are the cases, as the
      score does: given the set, their covariance is :math:`(f - 1) (d -
      1) / S^2` times that of the cases' summed risk and covariates
      (:func:`_chosen_covariance`)."""
    d, q = int(dead.sum()), int((~dead).sum())
    f = (n - d + 1) / (q + 1)
    own = r[dead]
    S = d / float(np.sum(1 / (own.sum() - own + f * (own + r[~dead].sum()))))
    if q > 1:
        spread = float(r[~dead].var(ddof=1))
    else:
        # From the cases, who are drawn by their risk: the mean over the
        # risk set of r is S / n, and of r^2 S / n times the cases' mean
        spread = max(S / n * (float(own.mean()) - S / n), 0.0)
    moves = (f - 1) ** 2 * float(own.var(ddof=1)) / d
    moves += f**2 * q * spread * (1 - q / (n - d))
    shared = d * (d - 1) * moves / S**4
    if not q:
        return shared, np.zeros(Z.shape[1])
    both = _chosen_covariance(r, r, Z, d)
    return shared, (f - 1) * (d - 1) / S**2 * both


def nested_case_control_parts(
    x: npt.NDArray,
    at_risk: npt.NDArray,
    case: npt.NDArray,
    code: npt.NDArray,
    Z: npt.NDArray,
    beta: npt.NDArray,
    mean: npt.NDArray,
    covariance: npt.NDArray,
) -> tuple[Parts, npt.NDArray, npt.NDArray]:
    r"""The baseline of a nested case-control sample and the running sums
    of its variance: ``(parts, deaths, risk sums)``, each at the distinct
    event times.

    ``x`` and ``at_risk`` are one value per set (its event time and how
    many of the cohort were at risk then); ``case``, ``code`` (the set)
    and ``Z`` one per row. In a set of :math:`m` with one case, drawn from
    :math:`n` at risk, the case adds :math:`1 / S_0`, :math:`S_0 =
    \frac{n}{m} \sum e^{\beta' Z}`. In a set of :math:`d` cases, each case
    :math:`i` adds :math:`1 / S_{0i}`,

    .. math::
        S_{0i} = \sum_{\text{other cases } j} e^{\beta' Z_j}
        + \frac{n - d + 1}{m - d + 1} \Big( e^{\beta' Z_i} +
        \sum_{\text{controls}} e^{\beta' Z} \Big):

    the other cases are known to be at risk and stand for themselves, and
    case :math:`i` with the controls is a sample of the :math:`n - d + 1`
    others. (SurPyval's own extension of the published estimator, which
    has one case a set.) It is the published one for :math:`d = 1`, and
    Breslow's for a set that holds everyone at risk. Its variance has the
    terms of :func:`_several_cases` more; ``covariance`` is the
    coefficients', which take its covariance with the score to that with
    them."""
    sets = x.shape[0]
    Zc = Z - mean
    eta = Zc @ beta
    shift = float(eta.max())
    with np.errstate(under="ignore", over="ignore"):
        r = np.exp(eta - shift)
        k = float(np.exp(-float(mean @ beta) - shift))
    m = np.bincount(code, minlength=sets)
    d = np.bincount(code[case], minlength=sets)
    up = ((at_risk - d + 1) / (m - d + 1))[code[case]]
    rz = r[:, None] * Zc

    def by_set(values: npt.NDArray, take: npt.NDArray) -> npt.NDArray:
        out = np.zeros((sets,) + values.shape[1:])
        np.add.at(out, code[take], values[take])
        return out

    own = code[case]
    S0 = (
        by_set(r, case)[own] - r[case] + up * (r[case] + by_set(r, ~case)[own])
    )
    S1 = (
        by_set(rz, case)[own]
        - rz[case]
        + up[:, None] * (rz[case] + by_set(rz, ~case)[own])
    )
    times, at = np.unique(x[own], return_inverse=True)
    steps = times.size
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        h = np.bincount(at, 1 / S0, minlength=steps)
        var = np.bincount(at, 1 / S0**2, minlength=steps)
        moved = np.zeros((steps, beta.size))
        np.add.at(moved, at, S1 / S0[:, None] ** 2)
        deaths = np.bincount(at, minlength=steps).astype(float)
        shared, score = np.zeros(steps), np.zeros((steps, beta.size))
        for s in np.flatnonzero((d > 1) & (at_risk > m)):
            rows = code == s
            more, both = _several_cases(
                at_risk[s], r[rows], case[rows], Zc[rows]
            )
            j = int(np.searchsorted(times, x[s]))
            shared[j] += more
            score[j] += both
        A = np.cumsum(h)
        parts = {
            "times": times,
            "A": A * k,
            "V": np.cumsum(var + shared) * k**2,
            "B": (np.cumsum(moved, axis=0) + np.outer(A, mean)) * k,
        }
        if shared.any():
            known = np.where(np.isnan(covariance), 0.0, covariance)
            parts["C"] = np.cumsum(score, axis=0) @ known * k
        return parts, deaths, deaths / (h * k)


def warn_where_no_bounds(parts: Parts, t: npt.NDArray) -> None:
    """Warn that the bounds at some of the times ``t`` are ``nan``: from
    the first death at which nobody of the subcohort was at risk to stand
    for the cohort, its sampling variance cannot be estimated."""
    unknown = np.isnan(parts["V"])
    if not unknown.any():
        return
    start = float(parts["times"][unknown][0])
    count = int(np.sum(t >= start))
    if count:
        warnings.warn(
            f"The bounds are nan at {count} of {t.size} time(s), those from "
            f"{start:g} on: at the death at {start:g} nobody is at risk in "
            "the sample who stands for the units of the cohort (or of one "
            "of its sampling strata) that were not sampled, so the variance "
            "due to the sampling cannot be estimated from there on. Ask for "
            "bounds "
            f"before {start:g}; the curve itself (sf, Hf) is given, but "
            "rests there on those who are left.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def parts_to_dict(parts: Parts) -> dict[str, Any]:
    """The running sums as plain lists, for ``to_dict``."""
    return {key: value.tolist() for key, value in parts.items()}


def parts_from_dict(stored: dict, p: int) -> Parts:
    """The running sums from :func:`parts_to_dict` (``p`` covariates)."""
    out = {key: np.array(value, dtype=float) for key, value in stored.items()}
    for key in ("B", "C", "C0", "N"):
        if key in out:
            out[key] = out[key].reshape(-1, p)
    return out
