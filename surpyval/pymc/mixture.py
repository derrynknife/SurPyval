"""A mixture of one family's lives as a PyMC model term, with its
components in a fixed order.

A mixture's posterior has a peak for every way of numbering its
components: swap the labels of two components and the likelihood is the
same. A sampler then wanders between the copies (or stays in one by
luck), and every per-component summary is a blend of components. The
usual cure, and the default here, is to number the components by one
parameter: :func:`mixture_likelihood` adds the constraint that the
``order`` parameter moves monotonically from component 0 to component
``m - 1``. By default (:data:`ORDER`) it is the family's scale or
location, in the direction that makes component 0 the one with the
shortest life: a Weibull's scale ``alpha`` increasing, an Exponential's
rate decreasing. Give that parameter PyMC's ordered transform
(``transform=pm.distributions.transforms.ordered``, on its log for a
scale, on minus its log for a rate) so that every draw satisfies it.
"""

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
from surpyval.pymc._optional import pymc, pytensor_tensor
from surpyval.pymc.likelihood import (
    _family,
    _log_windows,
    as_surpyval_data,
)

#: Not given: the family's own, from :data:`ORDER`.
_FIRST = object()
#: Each family's default order: the parameter that sets the length of
#: life with the shape held (a scale, a location, a mean or a rate), and
#: whether it increases or decreases from component 0, so that component
#: 0 is the one with the shortest life. A family with no such parameter
#: (Gompertz: both of its parameters move the life) has none, and
#: ``order=`` must be given.
ORDER: dict[str, tuple[str, str]] = {
    "Weibull": ("alpha", "increasing"),
    "Exponential": ("failure_rate", "decreasing"),
    "LogNormal": ("mu", "increasing"),
    "Gamma": ("beta", "decreasing"),
    "LogLogistic": ("alpha", "increasing"),
    "Normal": ("mu", "increasing"),
    "Gumbel": ("mu", "increasing"),
    "Logistic": ("mu", "increasing"),
    "Rayleigh": ("sigma", "increasing"),
    "InverseGaussian": ("mu", "increasing"),
    "GeneralizedGamma": ("mu", "increasing"),
    "BirnbaumSaunders": ("beta", "increasing"),
}
_DIRECTIONS = ("increasing", "decreasing")


def default_order(dist: Any) -> tuple[str, str] | None:
    """The family's default order, ``(parameter, direction)``, or
    ``None`` where it has none (:data:`ORDER`)."""
    from surpyval.utils.aliases import canonical_name

    return ORDER.get(canonical_name(dist))


def _components(pt: Any, dist: Any, params: dict, m: Any, what: str) -> tuple:
    """Each parameter as a vector of the ``m`` components' values, and
    ``m``."""
    names = list(dist.parameter_names)
    unknown = sorted(set(params) - set(names))
    missing = [p for p in names if p not in params]
    if unknown or missing:
        raise TypeError(
            f"{what}: give every parameter of {dist.name} "
            f"({', '.join(names)}) as one value per component"
            + (f"; {dist.name} has no {', '.join(unknown)}" if unknown else "")
            + (f"; missing {', '.join(missing)}" if missing else "")
            + "."
        )
    out = []
    for p in names:
        value = params[p]
        if not hasattr(value, "type"):
            value = np.asarray(value, dtype=float)
        tensor = pt.as_tensor_variable(value)
        if tensor.ndim != 1:
            raise ValueError(
                f"{what}: {p} must be a vector of one value per component; "
                f"it has {tensor.ndim} dimensions."
            )
        length = tensor.type.shape[0]
        if length is not None:
            if m is None:
                m = int(length)
            elif int(length) != m:
                raise ValueError(
                    f"{what}: {p} has {length} values for {m} components."
                )
        out.append(tensor)
    return out, m


def mixture_log_likelihood(
    dist: Any,
    data: Any = None,
    *,
    weights: Any,
    m: int | None = None,
    x: Any = None,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    xl: Any = None,
    xr: Any = None,
    tl: Any = None,
    tr: Any = None,
    **params: Any,
) -> Any:
    """
    The log-likelihood of a mixture of ``m`` lives of the family ``dist``
    as a pytensor expression: what ``surpyval.MixtureModel(dist, m)``
    maximises.

    In words: each unit's life comes from component ``k`` with
    probability ``weights[k]``. A failure at ``x`` contributes the log of
    ``sum_k w_k f_k(x)``; a unit right censored at ``x``, the log of
    ``sum_k w_k S_k(x)``; left censored, ``sum_k w_k F_k(x)``; interval
    censored, ``sum_k w_k [F_k(xr) - F_k(xl)]``; each times its count
    ``n``. A unit seen only inside the window ``(tl, tr]`` subtracts the
    log of the mixture's probability of the window, ``sum_k w_k
    [F_k(tr) - F_k(tl)]``. The sums are taken as log-sum-exp of the
    components' log terms, so a unit no single component explains well
    is not lost to underflow.

    Parameters
    ----------
    dist : distribution
        One of :data:`surpyval.pymc.SUPPORTED`, such as ``surpyval.Weibull``.
    data, x, c, n, t, xl, xr, tl, tr
        The data, as for :func:`surpyval.pymc.log_likelihood`.
    weights : vector
        The components' weights, summing to 1 (a ``pm.Dirichlet``).
    m : int, optional
        The number of components, where the vectors' length is not known
        before the graph runs.
    **params
        Every parameter of ``dist`` by name, each a vector of one value
        per component.

    Returns
    -------
    TensorVariable
        A scalar.

    Examples
    --------
    >>> import pytest; pt = pytest.importorskip("pytensor.tensor")
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.pymc import mixture_log_likelihood
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> fitted = sp.MixtureModel.fit(x, dist=sp.Weibull, m=2)
    >>> ll = mixture_log_likelihood(
    ...     sp.Weibull, x=x, weights=fitted.w,
    ...     alpha=fitted.params[:, 0], beta=fitted.params[:, 1])
    >>> round(float(ll.eval()), 4), round(fitted.log_likelihood, 4)
    (-48.7105, -48.7105)
    """
    what = "mixture_log_likelihood"
    pt = pytensor_tensor(what)
    return _mixture_term(
        pt, dist, data, weights, m, params, what, x, c, n, t, xl, xr, tl, tr
    )


def _mixture_term(
    pt: Any,
    dist: Any,
    data: Any,
    weights: Any,
    m: Any,
    params: dict,
    what: str,
    *arrays: Any,
) -> Any:
    x, c, n, t, xl, xr, tl, tr = arrays
    family = _family(dist, what)
    data = as_surpyval_data(
        what, data, x=x, c=c, n=n, t=t, xl=xl, xr=xr, tl=tl, tr=tr
    )
    dist._check_inside_support(data, every_row=True)
    theta, m = _components(pt, dist, params, m, what)
    if not hasattr(weights, "type"):
        weights = np.asarray(weights, dtype=float)
    w = pt.as_tensor_variable(weights)
    length = w.type.shape[0] if w.ndim == 1 else None
    if w.ndim != 1:
        raise ValueError(f"{what}: weights must be a vector, one a component.")
    if length is not None:
        m = int(length) if m is None else m
        if int(length) != m:
            raise ValueError(f"{what}: {length} weights for {m} components.")
    if m is None:
        raise ValueError(
            f"{what}: the number of components is not known before the "
            "graph runs: give m=."
        )
    support = tuple(float(s) for s in dist.support)
    rows = len(data.c)
    log_w = pt.log(w)
    if family.log_tails is not None:
        parts = [
            exact_rows(pt, family, support, data, [v[k] for v in theta])
            for k in range(m)
        ]
        stacked = pt.stack(
            [log_w[k] + own for k, (own, _) in enumerate(parts)]
        )
        terms, windows = pt.logsumexp(stacked, axis=0), None
        if parts[0][1] is not None:
            windows = pt.logsumexp(
                pt.stack(
                    [log_w[k] + seen for k, (_, seen) in enumerate(parts)]
                ),
                axis=0,
            )
        return pt.sum(
            np.asarray(data.n, dtype=float)
            * given_windows(pt, data, terms, windows)
        )
    # The rows whose window has next to no chance under any component are
    # taken given it: the components' shares are those among the units that
    # reached the window (one whose chance rounds to 0 has none).
    off: Any = None
    taken_terms: Any = 0.0
    seen = windowed(data, support)
    if seen is not None:
        by = [
            given_window(pt, family, seen, [v[k] for v in theta])
            for k in range(m)
        ]
        if by[0] is not None:
            taken = pt.any(pt.stack([g.taken for g in by]), axis=0) & pt.all(
                pt.stack([pt.or_(g.taken, g.lost) for g in by]), axis=0
            )
            off = rows_off(pt, seen, taken, rows)
            # (under JAX all the rows, and the others are dropped again)
            at = importlib.import_module("surpyval.pymc._rows").rows_first(
                taken
            )

            def padded(columns: list) -> Any:
                # (with a column of 0 after the rows: PyMC 5 has no softmax,
                # nor a slope of ``logsumexp``, of no rows)
                return pt.concatenate(
                    [pt.stack(columns), pt.zeros((m, 1))], axis=1
                )

            shares = pt.special.log_softmax(
                padded(
                    [
                        log_w[k] + pt.switch(g.lost[at], -1e300, g.edge[at])
                        for k, g in enumerate(by)
                    ]
                ),
                axis=0,
            )
            own, rest = (
                pt.logsumexp(
                    shares + padded([values[at] for values in part]), axis=0
                )
                for part in ([g.row for g in by], [g.rest for g in by])
            )
            taken_terms = pt.switch(
                taken,
                pt.set_subtensor(
                    pt.zeros(len(seen.places))[at], (own - rest)[:-1]
                ),
                0.0,
            )

    def rows_of(k: int) -> Any:
        """Component ``k``'s log term of every row, in row order."""
        p = [v[k] for v in theta]
        out = pt.zeros(rows)
        for mask, xs, fn in (
            (data.mask_o, data.x_o, family.log_df),
            (data.mask_r, data.x_r, family.log_sf),
            (data.mask_l, data.x_l, family.log_ff),
        ):
            index = np.flatnonzero(mask)
            if fn is family.log_sf:
                index, xs = lived(index, xs, support)
            if index.size:
                out = pt.set_subtensor(
                    out[index],
                    at_rows(pt, family, fn, xs.astype(float), p, off, index),
                )
        if data.mask_i.any():
            index = np.flatnonzero(data.mask_i)
            terms = _log_windows(
                pt,
                family,
                support,
                data.x_il.astype(float),
                data.x_ir.astype(float),
                np.zeros(index.size, dtype=int),
                p,
                None if off is None else off[index],
            )
            out = pt.set_subtensor(out[index], terms)
        return out

    stacked = pt.stack([log_w[k] + rows_of(k) for k in range(m)])
    total = pt.sum(
        np.asarray(data.n, dtype=float) * pt.logsumexp(stacked, axis=0)
    )
    if data.truncated_mask.any():
        index = np.flatnonzero(data.truncated_mask)
        windows = []
        for k in range(m):
            p = [v[k] for v in theta]
            windows.append(
                log_w[k]
                + _log_windows(
                    pt,
                    family,
                    support,
                    data.x_tl.astype(float),
                    data.x_tr.astype(float),
                    np.zeros(index.size, dtype=int),
                    p,
                    None if off is None else off[index],
                )
            )
        total = total - pt.sum(
            data.n_t.astype(float) * pt.logsumexp(pt.stack(windows), axis=0)
        )
        total = total + pt.sum(data.n_t.astype(float) * taken_terms)
    return total


def mixture_likelihood(
    dist: Any,
    data: Any = None,
    *,
    weights: Any,
    name: str = "likelihood",
    order: Any = _FIRST,
    m: int | None = None,
    x: Any = None,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    xl: Any = None,
    xr: Any = None,
    tl: Any = None,
    tr: Any = None,
    **params: Any,
) -> Any:
    """
    Add a mixture's censored and truncated likelihood
    (:func:`mixture_log_likelihood`) to the open PyMC model, as a
    ``pm.Potential`` called ``name``, with its components numbered in
    order of one parameter.

    Why the order: the likelihood is the same whichever component is
    called 0, so with ``m`` components the posterior has ``m!`` copies
    of every peak, and a sampler's draws of "component 0" are a blend of
    the components (label switching). Requiring the ``order`` parameter
    to move one way from component 0 to component ``m - 1`` keeps one
    copy. By default (:data:`ORDER`) it is the family's scale or
    location, in the direction that makes component 0 the one with the
    shortest life whatever the shapes: a Weibull's, LogLogistic's or
    Rayleigh's scale increasing; a LogNormal's, Normal's, Gumbel's,
    Logistic's, InverseGaussian's or GeneralizedGamma's ``mu``
    increasing; a BirnbaumSaunders' scale ``beta`` increasing; an
    Exponential's rate and a Gamma's rate ``beta`` decreasing. A
    Gompertz has no such parameter (both move its life), so ``order=``
    must be given for it. With the order fixed, a component's summaries
    mean "the component with the shortest (second shortest, ...) life at
    the same shape"; where two components have nearly the same value of
    the parameter, the order can still swap them between draws, and
    another ``order`` (one in which they differ) is the better choice.
    ``order=None`` leaves the labels free (for a sampler of the user's
    own that handles them).

    The constraint is a second Potential, ``name + "_order"``, which is
    0 where the parameter is in order and ``-inf`` elsewhere; give the
    parameter PyMC's ordered transform so that every draw satisfies it
    and the sampler never meets the wall: on its log for a scale
    (``alpha = exp(log_alpha)``, ``log_alpha`` ordered), on minus its log
    for a rate (``rate = exp(-z)``, ``z`` ordered).

    Parameters
    ----------
    dist, data, x, c, n, t, xl, xr, tl, tr, weights, m, **params
        As for :func:`mixture_log_likelihood`.
    name : str, default "likelihood"
        The name of the Potential.
    order : str, (str, str) or None, optional
        The parameter that orders the components, with ``"increasing"``
        (a name alone) or ``"decreasing"`` as a pair (``("beta",
        "decreasing")``); by default the family's own (:data:`ORDER`).
        ``None`` for no order.

    Returns
    -------
    TensorVariable
        The likelihood's Potential.

    Examples
    --------
    >>> import pytest; pm = pytest.importorskip("pymc")
    >>> import surpyval as sp
    >>> from surpyval.pymc import mixture_likelihood
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> with pm.Model() as model:
    ...     w = pm.Dirichlet("w", a=[1.0, 1.0])
    ...     log_alpha = pm.Normal(
    ...         "log_alpha", mu=2.0, sigma=1.0, shape=2,
    ...         transform=pm.distributions.transforms.ordered,
    ...         initval=[1.0, 2.5])
    ...     beta = pm.LogNormal("beta", mu=0.5, sigma=0.5, shape=2)
    ...     term = mixture_likelihood(
    ...         sp.Weibull, x=x, weights=w,
    ...         alpha=pm.math.exp(log_alpha), beta=beta)
    >>> [p.name for p in model.potentials]
    ['likelihood', 'likelihood_order']
    """
    what = "mixture_likelihood"
    pm = pymc(what)
    pt = pytensor_tensor(what)
    try:
        pm.modelcontext(None)
    except TypeError as err:
        raise TypeError(
            f"{what} adds a term to a PyMC model: call it inside "
            "`with pm.Model():`."
        ) from err
    names = (
        list(dist.parameter_names) if hasattr(dist, "parameter_names") else []
    )
    direction = "increasing"
    if order is _FIRST:
        found = default_order(dist)
        if found is None:
            raise ValueError(
                f"{what}: {getattr(dist, 'name', dist)} has no parameter "
                "that sets the length of life alone (each of "
                f"{', '.join(names)} moves it), so there is no default "
                "order of its components: give order='<parameter>' (or "
                "(name, 'decreasing')), or order=None for none."
            )
        order, direction = found
    elif isinstance(order, tuple):
        if len(order) != 2 or order[1] not in _DIRECTIONS:
            raise ValueError(
                f"{what}: order={order!r} must be a parameter's name, or a "
                "pair (name, 'increasing' or 'decreasing')."
            )
        order, direction = order
    if order is not None and order not in names:
        raise ValueError(
            f"{what}: order={order!r} is not a parameter of "
            f"{getattr(dist, 'name', dist)} ({', '.join(names)}); name "
            "one, or pass order=None for no order."
        )
    term = _mixture_term(
        pt, dist, data, weights, m, params, what, x, c, n, t, xl, xr, tl, tr
    )
    out = pm.Potential(name, term)
    if order is not None:
        value = params[order]
        if not hasattr(value, "type"):
            value = np.asarray(value, dtype=float)
        v = pt.as_tensor_variable(value)
        if direction == "increasing":
            in_order = pt.all(pt.gt(v[1:], v[:-1]))
        else:
            in_order = pt.all(pt.lt(v[1:], v[:-1]))
        pm.Potential(name + "_order", pt.switch(in_order, 0.0, -np.inf))
    return out


__all__ = [
    "ORDER",
    "default_order",
    "mixture_likelihood",
    "mixture_log_likelihood",
]
