"""Where the strips lie that a ceiling on the one curve is worked out over
(:mod:`._curve_ceiling` and :mod:`._normal_ceiling`)."""

import numpy as np
import numpy.typing as npt

#: Half the first strip about the fit, how much wider each next one is for its
#: distance, and the widest, all in the log of ``b``
_CENTRE, _FASTER, _WIDEST = 0.008, 2.0, 0.3


def edges_about(
    low: float,
    high: float,
    near: float,
    centre: float = _CENTRE,
    faster: float = _FASTER,
    widest: float = _WIDEST,
) -> npt.NDArray:
    """The edges of strips from ``low`` to ``high`` of which nearly all are
    settled at once: one with ``near``, a fit's, at its middle, and those on
    either side the wider the further they are from it, as there is more room
    below the fit.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters._strips import edges_about
    >>> [round(float(v), 3) for v in edges_about(0.9, 1.2, 1.0)]
    [0.9, 0.931, 0.976, 0.992, 1.008, 1.024, 1.075, 1.2]
    """
    if not low < near < high:
        many = int(np.ceil(np.log(high / low) / np.log(1.0 + widest)))
        edges = np.geomspace(low, high, many + 1)
        edges[0], edges[-1] = low, high
        return edges
    out = []
    for side, end in ((1.0, np.log(high / near)), (-1.0, np.log(near / low))):
        at = centre
        while at < end:
            out.append(near * np.exp(side * at))
            at += min(faster * at, widest)
    return np.unique([low, *out, high])
