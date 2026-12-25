"""Data that a copula family fits better and better as its dependence tends
to a perfect one, so that its likelihood has no finite maximum.

**With the margins held** each row is a point, an interval or a rectangle of
probabilities ``(u, v)``. As the family tends to ``v = u`` (or ``v = 1 - u``),
the density of a row seen in both series tends to 0 unless it is *on* that
line, exponentially in the parameter for the families here whose parameter
grows without bound and in ``1 / (1 - rho^2)`` for the Gaussian. A row on the
line has a density that grows without bound, as a power of the same. A
censored row's probability tends to that of the part of the line in its
rectangle. So the likelihood grows without bound where every row seen in both
series is on the line, at least one is, and every other row's rectangle has a
part of it; and one row off the line is enough for it to fall to nothing
there. (With truncation a row is divided by its window's mass, which can fall
as fast where the window leaves the line out: nothing is claimed of such a
row.) The order of the rows says nothing of this: any two are in one order, or
in the other. (For the Student-t a row off the line costs a power only, so
that data with many on it and a few off can run off too: that is left to the
likelihood.)

A row censored in both series whose rectangle only touches the line, at a
corner, has a probability that falls as ``1 / theta`` (for the elliptical ones
as ``sqrt(1 - rho^2)``), as the density of one on the line grows. So those on
the line have to outweigh those that touch it.

**Where the margins are fitted with the copula** they can put the rows on the
line. :func:`can_be_put_on_the_line` looks for margins of the families that
do, which proves that there is no maximum; it finding none proves nothing.
"""

from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt

#: How far from the line a row may be and count as on it: the rounding of
#: two known margins (a share of the distance to the nearest side, and
#: some of the last digits), and the accuracy to which a fit finds the
#: parameters of margins that map one series onto the other: so much, and
#: no more than such a share of the distance to the nearest side, as with
#: rare failures every probability is next to 0.
_ROUNDING, _FITTED, _FITTED_SHARE = 1e-12, 1e-6, 2e-3
#: The same for margins solved for (:func:`can_be_put_on_the_line`), as a
#: share of the range of the rows' probabilities: margins that grow flat
#: bring any rows together, and lose more likelihood than that gains.
_SOLVED, _LEAST_RANGE = 1e-9, 1e-3


def _limits(c: Any, exact: Any, low: Any, high: Any, bounds: tuple) -> tuple:
    """Each row's interval in one series, from its censoring code."""
    lower = onp.where(c == 0, exact, onp.where(c == 2, low, exact))
    upper = onp.where(c == 0, exact, onp.where(c == 2, high, exact))
    return (
        onp.where(c == -1, bounds[0], lower),
        onp.where(c == 1, bounds[1], upper),
    )


def on_the_line(
    sign: int, d0: dict, d1: dict, weights: Any, fitted: bool | float
) -> bool:
    """Whether the likelihood of the prepared series ``d0`` and ``d1``, held
    as they are, grows without bound towards ``v = u`` (``sign`` 1) or ``v =
    1 - u`` (-1). ``fitted`` says whether either margin was fitted to these
    data; or how far a row on the line may be from it."""
    counted = onp.asarray(weights) > 0
    c0, c1 = (onp.asarray(d["c"])[counted] for d in (d0, d1))
    both = (c0 == 0) & (c1 == 0)
    if not both.any():
        return False
    ends = []
    for c, d in ((c0, d0), (c1, d1)):
        exact, low, high = (d[k][counted] for k in ("u", "ulo", "uhi"))
        ends.append(_limits(c, exact, low, high, (0.0, 1.0)))
    (a, b), (e, f) = ends
    if sign < 0:
        e, f = 1.0 - f, 1.0 - e
    side = onp.minimum(a, 1.0 - a)
    off = _ROUNDING * side + 4e-16
    if fitted is True:
        near = onp.minimum(side, onp.minimum(e, 1.0 - e))
        near = onp.where(both, near, 0.5)
        off = onp.minimum(_FITTED, _FITTED_SHARE * near)
    elif fitted:
        off = onp.full(a.shape, float(fitted))
    if (onp.abs(a - e) > off)[both].any():
        return False
    # The part of the line in each other row's rectangle: a point is enough
    # where one series is seen; where neither is, one is a corner that touches
    part = onp.minimum(b, f) - onp.maximum(a, e)
    if (part < -off).any():
        return False
    neither = (c0 != 0) & (c1 != 0)
    counts = onp.asarray(weights, dtype=float)[counted]
    touching = counts[neither & (part <= off)].sum()
    return bool(counts[both].sum() > touching)


def _contradicted(sign: int, data: Any, i: int, j: int) -> bool:
    """Whether some two rows, censored ones included, are certain to be out
    of the order ``sign`` (1 increasing, -1 decreasing) in series ``i`` and
    ``j``: no curve in that order then passes through every row."""
    counted = data.n > 0
    ends = []
    for d in (i, j):
        x, c, xl, xr, _, _ = data.dimension(d)
        lower, upper = _limits(c, x, xl, xr, (-onp.inf, onp.inf))
        ends.append((lower[counted], upper[counted]))
    (a, b), (e, f) = ends
    if sign < 0:
        e, f = -f, -e
    # Among the rows certain to come before each in the first series, the
    # highest lower end in the second: past this row's upper end, the two are
    # in the other order. The same with the series changed over is the same
    # pair of rows seen from the other.
    order = onp.argsort(b, kind="stable")
    highest = onp.maximum.accumulate(onp.r_[-onp.inf, e[order]])
    before = onp.searchsorted(b[order], a, side="left")
    return bool(onp.any(highest[before] > f))


def in_one_order(sign: int, data: Any, i: int = 0, j: int = 1) -> bool:
    """Whether the rows could all lie on one increasing (``sign`` 1) or
    decreasing (-1) curve of series ``j`` against ``i``, with two different
    rows at least that see both, and no tie in one series alone."""
    both = (data.c[:, [i, j]] == 0).all(axis=1) & (data.n > 0)
    seen = onp.unique(data.x[both][:, [i, j]], axis=0)
    if len(seen) < 2 or any(
        onp.unique(seen[:, d]).size < len(seen) for d in (0, 1)
    ):
        return False
    return not _contradicted(sign, data, i, j)


def can_be_put_on_the_line(
    sign: int, copula: Any, joint: list, data: Any, pair: tuple = (0, 1)
) -> bool:
    """Whether margins of the families of ``joint`` (two ``_JointMargin``)
    are found that put every row seen in both series of ``pair`` on the line
    and leave every other row a part of it: with them held the likelihood
    grows without bound, so it has no maximum in the margins and the
    dependence together."""
    from scipy.optimize import least_squares
    from scipy.special import ndtri

    both = (data.c[:, list(pair)] == 0).all(axis=1) & (data.n > 0)
    if not both.any() or _contradicted(sign, data, *pair):
        return False
    x, y = onp.unique(data.x[both][:, list(pair)], axis=0).T.astype(float)
    first, second = joint
    split = first.n_free
    start = onp.concatenate([first.start, second.start])

    def margins(phi: npt.NDArray) -> list:
        return [first.build(phi[:split]), second.build(phi[split:])]

    def scores(model: Any, at: npt.NDArray) -> npt.NDArray:
        u = onp.asarray(model.ff(at), dtype=float)
        return onp.asarray(ndtri(onp.clip(u, 1e-15, 1.0 - 1e-15)))

    def apart(phi: npt.NDArray) -> npt.NDArray:
        one, two = margins(phi)
        if one is None or two is None:
            return onp.full(x.shape, 1e3)
        out = scores(one, x) - sign * scores(two, y)
        return onp.where(onp.isfinite(out), out, 1e3)

    with onp.errstate(all="ignore"):
        try:
            found = least_squares(
                apart, start, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200
            )
        except ValueError:
            return False
        models = margins(found.x)
        if any(m is None for m in models):
            return False
        dims = [
            copula._prepare_dim(m, *data.dimension(d))
            for m, d in zip(models, pair)
        ]
    if not all(
        onp.isfinite(d["logf"][both]).all()
        and (onp.abs(d["u"][both] - 0.5) < 0.5 - 1e-6).all()
        for d in dims
    ):
        return False
    spread = min(float(onp.ptp(d["u"][both])) for d in dims)
    if x.size > 1 and spread < _LEAST_RANGE:
        return False
    within = _SOLVED * (spread if x.size > 1 else 1.0)
    return on_the_line(sign, dims[0], dims[1], data.n, within)


def runs_off(
    sign: int,
    copula: Any,
    dims: list,
    margin_models: list,
    fitted: list,
    joint: bool,
    data: Any,
    pair: tuple = (0, 1),
) -> bool:
    """Whether the likelihood is found to grow without bound towards the
    perfect dependence ``sign`` of the series ``pair``: with the margins as
    they are, or, where they are fitted with the copula (``joint``), with
    others."""
    from .copula import _JointMargin

    i, j = pair
    if on_the_line(sign, dims[i], dims[j], data.n, fitted[i] or fitted[j]):
        return True
    return joint and can_be_put_on_the_line(
        sign,
        copula,
        [_JointMargin(margin_models[d], data, d) for d in pair],
        data,
        pair,
    )
