"""The rows of data as every likelihood of the package reads them.

A censored value is only known to lie inside its own truncation window
(``docs/Conventions.rst``, "Truncation conventions"). So a unit still
running at ``x`` that is in the data only because it failed by ``tr`` is
known to have failed, in ``(x, tr]``; and a unit found failed by ``x``,
seen only from ``tl`` on, failed in ``(tl, x]``. Both are intervals
(``c = 2``), whatever flag they were given with. Whatever counts failures,
or asks when they were, has to read the rows this way too, or the same
data give two answers.
"""

import numpy as np
import numpy.typing as npt


def codes_as_read(
    c: npt.ArrayLike, t: "npt.ArrayLike | None" = None
) -> npt.NDArray:
    """The censoring codes ``c`` as the likelihood reads them: 2 for a
    right-censored row with a finite right truncation and for a
    left-censored one with a finite left truncation, and as given
    otherwise. ``t`` holds the windows, ``[tl, tr]`` on its last axis
    (``None`` where there is no truncation); ``c`` can have a column for
    each series, as joint data do.

    Examples
    --------
    >>> from surpyval.utils.rows_as_read import codes_as_read
    >>> t = [[0, 9], [0, float("inf")], [1, float("inf")]]
    >>> codes_as_read([1, 1, -1], t)
    array([2, 1, 2])
    """
    codes = np.asarray(c)
    if t is None:
        return codes
    window = np.isfinite(np.asarray(t, dtype=float))
    inside = (codes == 1) & window[..., 1] | (codes == -1) & window[..., 0]
    return np.where(inside, 2, codes)


def known_to_have_failed(
    c: npt.ArrayLike, t: "npt.ArrayLike | None" = None
) -> npt.NDArray:
    """Which rows are of units known to have failed, at a known time or
    not: every row but those still running with no right truncation.

    Examples
    --------
    >>> from surpyval.utils.rows_as_read import known_to_have_failed
    >>> t = [[0, 9], [0, float("inf")], [0, float("inf")]]
    >>> known_to_have_failed([1, 1, 0], t)
    array([ True, False,  True])
    """
    return codes_as_read(c, t) != 1


def rows_as_read(
    x: npt.ArrayLike, c: npt.ArrayLike, t: "npt.ArrayLike | None" = None
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``(lower, upper, codes)``: each row's bounds and its code as the
    likelihood reads it (:func:`codes_as_read`). Every row that is not
    made an interval by its window is as given, an exact or censored value
    ``x`` as ``(x, x)``.

    Examples
    --------
    >>> from surpyval.utils.rows_as_read import rows_as_read
    >>> lower, upper, codes = rows_as_read([3.0, 5.0], [1, 0], [[0, 9]] * 2)
    >>> lower, upper, codes
    (array([3., 5.]), array([9., 5.]), array([2, 0]))
    """
    x = np.asarray(x, dtype=float)
    lower, upper = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    given = np.asarray(c)
    codes = codes_as_read(given, t)
    if t is not None:
        window = np.asarray(t, dtype=float)
        made = codes != given
        lower = np.where(made & (given == -1), window[:, 0], lower)
        upper = np.where(made & (given == 1), window[:, 1], upper)
    return lower, upper, codes
