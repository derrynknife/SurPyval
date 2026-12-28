"""SurPyval's censored and truncated likelihood as a PyMC model term."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from surpyval.pymc._exact import exact_rows, given_windows, lived
from surpyval.pymc._given_window import (
    at_rows,
    given_window,
    rows_off,
    windowed,
)
from surpyval.pymc._logp import FAMILIES, Family, log1mexp, negated
from surpyval.pymc._optional import pymc, pytensor_assert, pytensor_tensor
from surpyval.pymc._regression import (
    REGRESSION_KINDS,
    regression_kind,
    regression_theta,
)
from surpyval.utils.aliases import canonical_name
from surpyval.utils.surpyval_data import SurpyvalData, notation_as_data

SUPPORTED = tuple(FAMILIES)
#: The regression fitters the likelihood takes, on a baseline in
#: :data:`SUPPORTED`: proportional hazards (the log-linear link),
#: accelerated failure time and accelerated life.
REGRESSION = REGRESSION_KINDS

_DATA_ARGS = ("x", "c", "n", "t", "xl", "xr", "tl", "tr")


def _family(dist: Any, what: str) -> Family:
    """The pytensor functions of ``dist``, or a refusal naming the
    families that have them."""
    name = getattr(dist, "name", None)
    # By the canonical name: an alias (Gauss, Galton) is its distribution
    family = canonical_name(dist) if isinstance(name, str) else name
    if hasattr(dist, "dist") and hasattr(dist, "params"):
        raise TypeError(
            f"{what} takes the distribution, such as surpyval.Weibull, not "
            f"a fitted model ({type(dist).__name__}). To start from a "
            "fitted model's estimates, use prior_from_model(model)."
        )
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(
            f"{what} has no PyMC likelihood for {name or dist!r}. It "
            f"supports {', '.join(SUPPORTED)}: pass one of those (as "
            "surpyval.Weibull, ...)."
        )
    return FAMILIES[family]


def as_surpyval_data(
    what: str,
    data: Any = None,
    takes_covariates: bool = False,
    **arrays: Any,
) -> SurpyvalData:
    """``data`` as a :class:`SurpyvalData`, or one built from the arrays
    in SurPyval's usual forms, with the checks every ``fit`` runs. The
    arrays keep their order (``group_and_sort=False``), so a parameter
    given per row lines up with the rows as passed. What the data hold and
    ``what`` has no place for (event types, and the covariates unless
    ``takes_covariates``) is refused."""
    given = [k for k in _DATA_ARGS if arrays.get(k) is not None]
    data = notation_as_data(data)
    if isinstance(data, SurpyvalData):
        if given:
            raise TypeError(
                f"{what}: data is a SurpyvalData, which holds the data: "
                f"leave out {', '.join(repr(g) for g in given)} (or pass "
                "the arrays and no SurpyvalData)."
            )
        from surpyval.utils.weights import BAYES_WHY, refuse_weighted_data

        refuse_weighted_data(
            data,
            what,
            BAYES_WHY,
            "Fit by maximum likelihood with the weights (Weibull.fit(data)), "
            "whose robust covariance gives valid Wald intervals, or pass "
            "the data without its weights (data.x, data.c, data.n, data.t).",
        )
        from surpyval.utils.surpyval_data import (
            refuse_multi_state,
            refuse_unused_parts,
        )

        refuse_multi_state(data, what)
        refuse_unused_parts(data, what, takes_covariates)
        return data
    if data is not None:
        if hasattr(data, "to_xcnt") or hasattr(data, "x_i"):
            raise TypeError(
                f"{what} takes lifetime data (a SurpyvalData or the x, c, "
                f"n, t arrays), not a {type(data).__name__}."
            )
        if arrays.get("x") is not None:
            raise TypeError(
                f"{what}: give the times once, as data or as x, not both."
            )
        arrays["x"] = data
    if arrays.get("x") is None and arrays.get("xl") is None:
        raise ValueError(
            f"{what} needs data: a SurpyvalData, or the times as x (with "
            "c, n, t, tl, tr as needed) or as xl and xr."
        )
    return SurpyvalData(**arrays, group_and_sort=False)


def _parameters(
    pt: Any, dist: Any, params: dict, rows: int, what: str
) -> list:
    """Each of ``dist``'s parameters as a tensor, in its order: a scalar,
    or one value per data row (checked when the graph runs where the
    length is not known before)."""
    names = list(dist.parameter_names)
    unknown = sorted(set(params) - set(names))
    if unknown:
        raise TypeError(
            f"{what}: {dist.name} has no parameter "
            f"{', '.join(repr(u) for u in unknown)}; its parameters are "
            f"{', '.join(names)}."
        )
    missing = [p for p in names if p not in params]
    if missing:
        raise TypeError(
            f"{what}: give every parameter of {dist.name} "
            f"({', '.join(names)}); missing {', '.join(missing)}. Each is "
            "a PyMC variable, a pytensor expression or a number."
        )
    out = []
    for p in names:
        value = params[p]
        if not hasattr(value, "type"):
            value = np.asarray(value, dtype=float)
        tensor = pt.as_tensor_variable(value)
        if tensor.ndim > 1:
            raise ValueError(
                f"{what}: {p} has {tensor.ndim} dimensions. A parameter "
                f"is a scalar or one value per data row (length {rows})."
            )
        if tensor.ndim == 1:
            length = tensor.type.shape[0]
            if length is not None and length != rows:
                raise ValueError(
                    f"{what}: {p} has {length} values and the data "
                    f"{rows} rows. A parameter is a scalar or one value "
                    "per row, in the order of the data's rows."
                )
            if length is None:
                tensor = pytensor_assert(
                    f"{what}: {p} must have one value per data row "
                    f"({rows}), in the order of the data's rows"
                )(tensor, pt.eq(tensor.shape[0], rows))
        out.append(tensor)
    return out


def _take(params: list, index: np.ndarray) -> list:
    return [p if p.ndim == 0 else p[index] for p in params]


def _log_windows(
    pt: Any,
    family: Family,
    support: tuple,
    lo: np.ndarray,
    hi: np.ndarray,
    index: np.ndarray,
    params: list,
    off: Any = None,
) -> Any:
    """``log[F(hi) - F(lo)]`` for each window, with a bound outside the
    support (or infinite) taken as its limit, the rows ``index``.

    A bound so far in its tail that the probability beyond it rounds to 0
    is taken as its limit too, as ``fit`` takes it: its log, ``-inf``,
    would otherwise put a NaN into the gradient (a ``switch`` sends 0 to
    the branch it drops, and ``0 * inf`` is NaN). Which bounds those are
    depends on the parameters, so it is decided in the graph, with no
    gradient; and every form is evaluated, on the rows it does not serve,
    at the family's ``centre``, where it is finite. The rows that are
    ``off`` (one value a row, decided in the graph) are 0."""
    still = importlib.import_module("pytensor.gradient").disconnected_grad
    lo_in = np.isfinite(lo) & (lo > support[0])
    hi_in = np.isfinite(hi) & (hi < support[1])
    some = lo_in | hi_in
    out = pt.zeros(len(lo))
    if not some.any():
        return out
    rows = np.flatnonzero(some)
    p = _take(params, index[rows])
    centre = still(family.centre(pt, *p) * pt.ones(len(rows)))
    lo_ok, hi_ok = lo_in[rows], hi_in[rows]
    if off is not None:
        lo_ok = pt.and_(lo_ok, negated(pt, off[rows]))
        hi_ok = pt.and_(hi_ok, negated(pt, off[rows]))
    # each bound, or the centre where it is not inside the support
    lo_x = pt.switch(lo_ok, np.where(lo_in[rows], lo[rows], 0.0), centre)
    hi_x = pt.switch(hi_ok, np.where(hi_in[rows], hi[rows], 0.0), centre)
    # A bound counts where the probability beyond it is not 0. (What no row
    # has, an end of its window or both, is not worked out for any.)
    none = pt.zeros(len(rows), dtype=bool)
    lo_on, hi_on = none, none
    if lo_in.any():
        below = still(family.log_ff(pt, lo_x, *p))
        lo_on = pt.and_(lo_ok, negated(pt, pt.isinf(below)))
    if hi_in.any():
        above = still(family.log_sf(pt, hi_x, *p))
        hi_on = pt.and_(hi_ok, negated(pt, pt.isinf(above)))
    both = pt.and_(lo_on, hi_on)
    only_hi = pt.and_(negated(pt, lo_on), hi_on)
    only_lo = pt.and_(lo_on, negated(pt, hi_on))
    any_both = bool(np.any(lo_in & hi_in))
    # F(b) - F(a) from the CDF in the lower half and from the survival
    # function in the upper, where F rounds to 1.
    ends = []
    if any_both:
        ends = [pt.switch(both, lo_x, centre), pt.switch(both, hi_x, centre)]

    def logs(log: Any, *ages: Any) -> list:
        """``log`` at each of the ``ages``: as one vector where the family's
        graph is large, as pytensor takes long over many copies of it (of a
        small one they compile with less memory)."""
        if not family.large or len(ages) == 1:
            return [log(pt, age, *p) for age in ages]
        own = [v if v.ndim == 0 else v[None, :] for v in p]
        found = log(pt, pt.stack(list(ages)), *own)
        return [found[k] for k in range(len(ages))]

    values = pt.zeros(len(rows))
    log_f, log_s = [], []
    if hi_in.any():
        *log_f, up_to_hi = logs(
            family.log_ff, *ends, pt.switch(only_hi, hi_x, centre)
        )
        values = pt.switch(only_hi, up_to_hi, values)
    if lo_in.any():
        *log_s, from_lo = logs(
            family.log_sf, *ends, pt.switch(only_lo, lo_x, centre)
        )
        values = pt.switch(only_lo, from_lo, values)
    if any_both:
        (log_fa, log_fb), (log_sa, log_sb) = log_f, log_s
        upper = log_fa > -np.log(2.0)
        lower_d = pt.switch(
            pt.and_(both, negated(pt, upper)), log_fa - log_fb, -1.0
        )
        upper_d = pt.switch(pt.and_(both, upper), log_sb - log_sa, -1.0)
        two = pt.switch(
            upper,
            log_sa + log1mexp(pt, upper_d),
            log_fb + log1mexp(pt, lower_d),
        )
        values = pt.switch(both, two, values)
    return pt.set_subtensor(out[rows], values)


def log_likelihood(
    dist: Any,
    data: Any = None,
    *,
    x: Any = None,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    xl: Any = None,
    xr: Any = None,
    tl: Any = None,
    tr: Any = None,
    Z: Any = None,
    **params: Any,
) -> Any:
    """
    SurPyval's log-likelihood of the data as a pytensor expression of
    the parameters, the term :func:`censored_likelihood` adds to a model.

    Each row contributes its own term, times its count ``n``: ``log f(x)``
    for a failure (``c = 0``), ``log S(x)`` right censored (``c = 1``),
    ``log F(x)`` left censored (``c = -1``) and ``log[F(xr) - F(xl)]``
    interval censored (``c = 2``); a row observed only inside the window
    ``(tl, tr]`` subtracts ``log[F(tr) - F(tl)]``. A censored row with a
    finite truncation bound on its censored side is an interval ending at
    that bound, as in ``fit``. This is the likelihood ``fit`` maximises,
    equal to the distribution's to rounding.

    Parameters
    ----------
    dist : distribution or regression fitter
        One of :data:`SUPPORTED`, such as ``surpyval.Weibull``; or a
        proportional hazards, accelerated failure time or accelerated
        life fitter on one of them (``surpyval.WeibullPH``,
        ``surpyval.AFT(surpyval.Gamma)``,
        ``surpyval.AcceleratedLife(surpyval.Weibull, Power)``), whose
        likelihood with covariates is then the term (see :data:`REGRESSION`).
    data : SurpyvalData or array-like, optional
        The data; an array is taken as ``x``.
    x, c, n, t, xl, xr, tl, tr : array-like, optional
        The data as arrays in SurPyval's usual forms (see
        :doc:`/Conventions`), checked as ``fit`` checks them, and kept in
        the order given.
    Z : array-like, optional
        With a regression fitter: the covariates (or stresses), one row
        per data row in the data's row order.
    **params
        Every parameter of ``dist`` by name (``alpha=..., beta=...``): a
        number, a PyMC variable or a pytensor expression. A scalar applies
        to every row; a vector of one value per row (``len(data)``, in the
        data's row order) gives each row its own, for covariates. With a
        regression fitter: the baseline's parameters (scalars) and the
        coefficients, by name (``coef_0=...``) or as one vector
        (``coefs=b``), or the life model's parameters (``a=..., n=...``).

    Returns
    -------
    TensorVariable
        A scalar: the sum of the rows' terms.

    Examples
    --------
    >>> import pytest; pt = pytest.importorskip("pytensor.tensor")
    >>> import surpyval as sp
    >>> from surpyval.pymc import log_likelihood
    >>> ll = log_likelihood(sp.Weibull, x=[1, 3, [2, 4]], c=[0, 1, 2],
    ...                     alpha=3.0, beta=1.5)
    >>> round(float(ll.eval()), 6)
    -3.440673
    >>> data = sp.SurpyvalData(x=[1, 3, [2, 4]], c=[0, 1, 2])
    >>> round(float(sp.Weibull._log_likelihood(data, 3.0, 1.5, 0, 0, 1)), 6)
    -3.440673
    """
    what = "log_likelihood"
    pt = pytensor_tensor(what)
    return _term(pt, dist, data, params, Z, what, x, c, n, t, xl, xr, tl, tr)


def _term(
    pt: Any,
    dist: Any,
    data: Any,
    params: dict,
    Z: Any,
    what: str,
    *arrays: Any,
) -> Any:
    x, c, n, t, xl, xr, tl, tr = arrays
    kind = regression_kind(dist)
    if kind is None:
        if Z is not None:
            raise TypeError(
                f"{what}: Z= is for a regression fitter (surpyval.WeibullPH, "
                "...); with a distribution, give each row its parameter "
                "instead (alpha=pm.math.exp(Z @ b))."
            )
        family = _family(dist, what)
    data = as_surpyval_data(
        what,
        data,
        takes_covariates=kind is not None,
        x=x,
        c=c,
        n=n,
        t=t,
        xl=xl,
        xr=xr,
        tl=tl,
        tr=tr,
    )
    if kind is None:
        return _build(pt, dist, family, data, params, what)
    if getattr(data, "Z", None) is not None:
        if Z is not None:
            raise TypeError(
                f"{what}: the SurpyvalData holds the covariates; leave out "
                "Z=."
            )
        Z = data.Z
    return _build_regression(pt, dist, kind, data, Z, params, what)


def _build(
    pt: Any,
    dist: Any,
    family: Family,
    data: SurpyvalData,
    params: dict,
    what: str,
) -> Any:
    dist._check_inside_support(data, every_row=True)
    rows = len(data.c)
    theta = _parameters(pt, dist, params, rows, what)
    return _sum_rows(pt, dist, family, data, theta)


def _build_regression(
    pt: Any,
    fitter: Any,
    kind: str,
    data: SurpyvalData,
    Z: Any,
    params: dict,
    what: str,
) -> Any:
    """The term of a regression fitter: its baseline's functions with the
    covariates entered as the fitter enters them."""
    Z = _covariates(Z, len(data.c), what)
    fitter.dist._check_inside_support(data, every_row=True)
    family, theta, _ = regression_theta(pt, fitter, kind, Z, params, what)
    return _sum_rows(pt, fitter.dist, family, data, theta)


def _covariates(Z: Any, rows: int, what: str) -> np.ndarray:
    if Z is None:
        raise TypeError(
            f"{what}: a regression fitter needs the covariates, Z= (one "
            "row per data row, in the data's row order)."
        )
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    if Z.ndim != 2 or Z.shape[0] != rows:
        raise ValueError(
            f"{what}: Z must have one row per data row ({rows}); it has "
            f"shape {Z.shape}."
        )
    if not np.all(np.isfinite(Z)):
        raise ValueError(
            f"{what}: Z has missing or infinite values; drop those rows "
            "(with their data) first."
        )
    return Z


def _sum_rows(
    pt: Any,
    dist: Any,
    family: Family,
    data: SurpyvalData,
    theta: list,
) -> Any:
    support = tuple(float(s) for s in dist.support)
    total: Any = pt.as_tensor_variable(np.float64(0.0))
    if family.log_tails is not None:
        terms, windows = exact_rows(pt, family, support, data, theta)
        return pt.sum(
            np.asarray(data.n, dtype=float)
            * given_windows(pt, data, terms, windows)
        )
    # The rows whose window has next to no chance are taken given it
    off: Any = None
    seen = windowed(data, support)
    if seen is not None:
        given = given_window(pt, family, seen, _take(theta, seen.places))
        if given is not None:
            off = rows_off(pt, seen, given.taken, rows=len(data.c))
            n = np.asarray(data.n, dtype=float)[seen.places]
            total = pt.sum(n * (given.row - given.rest))
    for mask, xs, ns, fn in (
        (data.mask_o, data.x_o, data.n_o, family.log_df),
        (data.mask_r, data.x_r, data.n_r, family.log_sf),
        (data.mask_l, data.x_l, data.n_l, family.log_ff),
    ):
        index = np.flatnonzero(mask)
        if fn is family.log_sf:
            some = np.isin(index, lived(index, xs, support)[0])
            index, xs, ns = index[some], xs[some], ns[some]
        if index.size:
            terms = at_rows(
                pt,
                family,
                fn,
                xs.astype(float),
                _take(theta, index),
                off,
                index,
            )
            total = total + pt.sum(ns.astype(float) * terms)
    if data.mask_i.any():
        index = np.flatnonzero(data.mask_i)
        terms = _log_windows(
            pt,
            family,
            support,
            data.x_il.astype(float),
            data.x_ir.astype(float),
            index,
            theta,
            None if off is None else off[index],
        )
        total = total + pt.sum(data.n_i.astype(float) * terms)
    if data.truncated_mask.any():
        index = np.flatnonzero(data.truncated_mask)
        terms = _log_windows(
            pt,
            family,
            support,
            data.x_tl.astype(float),
            data.x_tr.astype(float),
            index,
            theta,
            None if off is None else off[index],
        )
        total = total - pt.sum(data.n_t.astype(float) * terms)
    return total


def censored_likelihood(
    dist: Any,
    data: Any = None,
    *,
    name: str = "likelihood",
    x: Any = None,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    xl: Any = None,
    xr: Any = None,
    tl: Any = None,
    tr: Any = None,
    Z: Any = None,
    **params: Any,
) -> Any:
    """
    Add SurPyval's censored and truncated likelihood of the data to the
    open PyMC model, as a ``pm.Potential`` called ``name``.

    The term is :func:`log_likelihood`: every row type SurPyval fits
    (failures, right, left and interval censoring, left and right
    truncation, counts) with the distribution's own stable formulas. The
    parameters are anything PyMC can build on: random variables,
    expressions of them (``pm.math.exp(log_alpha[0])``), or numbers.

    Parameters
    ----------
    dist : distribution or regression fitter
        As for :func:`log_likelihood`: one of :data:`SUPPORTED`, or a
        proportional hazards, accelerated failure time or accelerated
        life fitter on one of them, with ``Z``.
    data : SurpyvalData or array-like, optional
        The data; an array is taken as ``x``.
    name : str, default "likelihood"
        The name of the Potential in the model; give each data set its
        own.
    x, c, n, t, xl, xr, tl, tr : array-like, optional
        The data as arrays in SurPyval's usual forms, checked as ``fit``
        checks them, and kept in the order given.
    **params
        Every parameter of ``dist`` by name: a scalar applies to every
        row, a vector of one value per row (``len(data)``, in the data's
        row order) gives each row its own, as with covariates
        (``alpha=pm.math.exp(Z @ b)``). With a regression fitter, as for
        :func:`log_likelihood`.
    Z : array-like, optional
        With a regression fitter: the covariates, one row per data row.

    Returns
    -------
    TensorVariable
        The Potential. It counts in sampling and in ``pm.find_MAP``, as
        an observed variable would; like any Potential it is not drawn by
        ``pm.sample_prior_predictive`` or ``sample_posterior_predictive``
        and is not in the ``log_likelihood`` group LOO and WAIC read.

    Examples
    --------
    >>> import pytest; pm = pytest.importorskip("pymc")
    >>> import surpyval as sp
    >>> from surpyval.pymc import censored_likelihood
    >>> with pm.Model() as m:
    ...     beta = pm.LogNormal("beta", mu=0.5, sigma=0.5)
    ...     alpha = pm.LogNormal("alpha", mu=3.0, sigma=1.0)
    ...     term = censored_likelihood(
    ...         sp.Weibull, x=[12, 18, 25, 30], c=[0, 0, 1, 1],
    ...         alpha=alpha, beta=beta, name="tests")
    >>> [p.name for p in m.potentials]
    ['tests']
    """
    what = "censored_likelihood"
    pm = pymc(what)
    pt = pytensor_tensor(what)
    try:
        pm.modelcontext(None)
    except TypeError as err:
        raise TypeError(
            f"{what} adds a term to a PyMC model: call it inside "
            "`with pm.Model():`."
        ) from err
    term = _term(pt, dist, data, params, Z, what, x, c, n, t, xl, xr, tl, tr)
    return pm.Potential(name, term)
