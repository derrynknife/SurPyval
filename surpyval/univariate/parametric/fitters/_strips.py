"""Where the strips lie that a ceiling on the one curve is worked out over
(:mod:`._curve_ceiling` and :mod:`._normal_ceiling`)."""

import numpy as np
import numpy.typing as npt

#: The first strips, in the log of ``b``: half the one about the fit; and for
#: those above it and those below, how much wider each is for its distance from
#: the fit, the widest, how far that holds, and the widest from there on.
#: (Found by trying: with these most proofs take one step or two.)
_CENTRE = 0.005
_LAYOUT = {1.0: (2.0, 0.4, np.inf, 0.4), -1.0: (1.0, 0.2, 1.6, 0.4)}


def edges_about(
    low: float,
    high: float,
    near: float,
    centre: float = _CENTRE,
    layout: "dict[float, tuple[float, float, float, float]]" = _LAYOUT,
) -> npt.NDArray:
    """The edges of strips from ``low`` to ``high`` of which nearly all are
    settled at once: one with ``near``, a fit's, at its middle, and those on
    either side the wider the further they are from it, as there is more room
    below the fit.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters._strips import edges_about
    >>> [round(float(v), 3) for v in edges_about(0.9, 1.1, 1.0)]
    [0.9, 0.923, 0.961, 0.98, 0.99, 0.995, 1.005, 1.015, 1.046, 1.1]
    """
    if not low < near < high:
        many = int(np.ceil(np.log(high / low) / layout[1.0][1]))
        edges = np.geomspace(low, high, many + 1)
        edges[0], edges[-1] = low, high
        return edges
    out = []
    for side, end in ((1.0, np.log(high / near)), (-1.0, np.log(near / low))):
        faster, widest, until, beyond = layout[side]
        at = centre
        while at < end:
            out.append(near * np.exp(side * at))
            at += min(faster * at, widest) if at < until else beyond
    return np.unique([low, *out, high])
