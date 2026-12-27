"""Which rows a condition decided in the graph holds for.

:func:`rows_first` is ``pytensor.tensor.nonzero`` of a vector, so that a form
is worked out for no more rows than need it. JAX compiles no graph whose sizes
depend on values (``pm.sample(nuts_sampler="numpyro")``): there, and only
there, all the rows are given, those for which the condition holds first. So
what is worked out for the rows is to be dropped where it does not hold.

Imported only by the helpers that have found pytensor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor.tensor as pt
from pytensor.compile import optdb
from pytensor.graph.rewriting.basic import dfs_rewriter, node_rewriter
from pytensor.tensor.basic import Nonzero


class RowsFirst(Nonzero):
    """``nonzero``, under a name of its own: JAX's rewrite below is for
    these alone."""


@node_rewriter([RowsFirst])
def _all_rows(fgraph: Any, node: Any) -> list:
    """Every row once, those that are true first."""
    return [pt.argsort(pt.eq(node.inputs[0], np.array(False)), kind="stable")]


optdb.register(
    "surpyval_rows_first", dfs_rewriter(_all_rows), "jax", position=100
)


def rows_first(truth: Any) -> Any:
    """The rows for which the boolean vector ``truth`` holds; under JAX the
    others after them."""
    return RowsFirst()(truth)
