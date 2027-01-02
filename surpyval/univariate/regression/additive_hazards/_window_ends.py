"""The ends of a life's interval, and which of them say anything of the hazard
there.

An additive hazards fit keeps its hazard from below 0 at every time at which a
life was seen: at a failure, at a last sighting and at an inspection. An
interval can also start or stop where nothing was seen: where the life's own
window opens (its entry, or the start of the baseline's support) or closes.
"Failed before x" is the interval ``(0, x]``, and says that the cumulative
hazard at ``x`` is above 0, not that the hazard at 0 is: a protective row's
hazard is negative there on every baseline whose own starts from 0. Such an
end asks what a truncation time does, however the life is written: that the
cumulative hazard is not below 0 there, and, where the window closes, that the
hazard is not either.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def interval_ends(
    data: Any, start: float
) -> list[tuple[npt.NDArray, npt.NDArray, bool]]:
    """The ends of the intervals of ``data`` as ``(x, Z, observed)``, of a
    baseline whose support starts at ``start``: not observed where an end is
    the end of the life's own window."""
    left = np.asarray(data.x_il, dtype=float)
    right = np.asarray(data.x_ir, dtype=float)
    if not left.size:
        return []
    Z = np.asarray(data.Z_i)
    entry, exit_ = np.asarray(data.t, dtype=float)[data.mask_i].T
    opens = left <= np.maximum(entry, start)
    closes = right >= exit_
    return [
        (left[~opens], Z[~opens], True),
        (left[opens], Z[opens], False),
        (right[~closes], Z[~closes], True),
        (right[closes], Z[closes], False),
    ]
