"""Units' ids, one per row: the numpy array a dataset keeps them in, and
the plain Python values messages, records and lookups take."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["id_array", "plain_ids"]


def plain_ids(ids: Any) -> list:
    """Units' ids as a list of plain Python values (``ids`` a dataset's
    array, or any sequence of ids): what messages, records and lookups
    take, with no numpy scalar in them."""
    if isinstance(ids, np.ndarray):
        return ids.tolist()
    return [v.item() if isinstance(v, np.generic) else v for v in ids]


def id_array(ids: Any) -> np.ndarray:
    """Units' ids, one per row, as the numpy array a dataset keeps: whole
    numbers as integers, other numbers as floats, and text, tuples or ids
    of mixed kinds as an object array holding each id as given (numpy
    would turn ``[1, "a"]`` into two strings, and a tuple into a row)."""
    if isinstance(ids, np.ndarray) and ids.ndim == 1:
        if ids.dtype.kind in "iuf" or ids.dtype == object:
            return ids
    values = [ids] if isinstance(ids, (str, bytes)) else list(ids)
    plain = [v.item() if isinstance(v, np.generic) else v for v in values]
    if plain and all(
        isinstance(v, int) and not isinstance(v, bool) for v in plain
    ):
        try:
            return np.array(plain, dtype=np.int64)
        except OverflowError:  # past int64: kept as Python's ints
            pass
    elif plain and all(isinstance(v, float) for v in plain):
        return np.array(plain, dtype=float)
    out = np.empty(len(plain), dtype=object)
    for k, v in enumerate(plain):
        out[k] = v
    return out
